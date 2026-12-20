"""CPU-only synthetic checks. Never open MRI or create an optimizer."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from condition_flow import ADAPTIVE_FORMAT, FLOOR_FORMAT, FORMAT, ConditionFlow, STAGES
from model import criterion_for
from phase_matching import PhaseMatching, euler, lift, pair
from test_velocity import synthetic
from test_full import ToyMasks, fixture
from train_scratch import Reader, build, configure, loss_step, perturb
from velocity_cg import encoding_weight

CPU = torch.device("cpu")


class ConditionChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(932)
        self.cfg = configure(fp32=True)
        cfg = self.cfg["model"]
        cfg.update(cg_steps=3, transport={"width": 8, "steps": 3, "sigma": 0.05})
        cfg["design"].update(points_per_step=50, chunk=110)
        self.batch = b = synthetic(2, 4, 9, 11, 2, CPU)
        mask = b["inputs"][1][0, 0, 0, :, :, :, 0]
        b["geometry"] = dict(nt=4, fov=[4.0, 22.0, 18.0])
        b["descriptor"] = dict(
            mask=mask.clone(),
            ts=[0, 1, 2, 3],
            family="gaussian",
            anatomy="Aorta",
            spacing_xyz_mm=[2.0, 2.0, 2.0],
        )

    def fresh(self, name):
        torch.manual_seed(2026)
        return build(self.cfg, name, CPU)[0]

    def apply(self, net):
        b = self.batch
        return net(*b["inputs"], b["venc"], **b["geometry"], descriptor=b["descriptor"], details=True)

    def test_dynamic_and_static_masks_survive_streaming(self):
        class Static(ToyMasks):
            def get(self, *args):
                p, info = super().get(*args)
                return p[0], dict(info, method="uih")

        with tempfile.TemporaryDirectory() as tmp:
            case = fixture(Path(tmp), shape=(4, 7, 2, 9, 11, 4))
            self.cfg["data"].update(frames=4, x_slices=2, samples_per_case=2)
            meta = {"toy": (dict(nt=7, fov=[8.0, 22.0, 18.0]), [2.0, 2.0, 2.0], "Aorta")}
            for sampling in (Static(), ToyMasks()):
                reader = Reader(self.cfg, CPU, meta)
                reader.sampling = sampling
                batches = list(reader.train_batches([case], 2026, 1, 0, True))
                self.assertEqual(len(batches), 2)
                for _, batch in batches:
                    desc = batch["descriptor"]
                    self.assertEqual(desc["mask"].shape, (7, 9, 11))
                    observed = torch.from_numpy(desc["mask"][desc["ts"]])
                    self.assertTrue(torch.equal(observed, batch["mask"][0, 0, 0, :, :, :, 0]))
                restored = next(reader.train_batches([case], 2026, 1, 1, True))[1]
                self.assertEqual(restored["descriptor"]["ts"], batches[1][1]["descriptor"]["ts"])

    @torch.no_grad()
    def test_production_width(self):
        self.cfg = configure(fp32=True)
        base = self.fresh("S5").eval()
        flow = self.fresh("S6").eval()
        self.assertEqual(sum(p.numel() for p in flow.transport.parameters()), 1941286)
        self.assertEqual(sum(p.numel() for p in base.film.parameters()), 2944)
        torch.testing.assert_close(self.apply(base)[0], self.apply(flow)[0], rtol=1.0e-4, atol=1.0e-5)

    def test_common_and_difference_operator(self):
        h = torch.randn(1, 4, 3, 5, dtype=torch.complex64)
        u = torch.randn_like(h)
        weighted = encoding_weight(h, 1 / 16)
        torch.testing.assert_close(weighted.mean(1), h.mean(1))
        torch.testing.assert_close(weighted[:, 1:] - weighted[:, :1], (h[:, 1:] - h[:, :1]) / 16)
        torch.testing.assert_close(
            (u.conj() * weighted).sum(), (encoding_weight(u, 1 / 16).conj() * h).sum()
        )
        self.assertGreaterEqual((h.conj() * weighted).real.sum(), h.abs().square().sum() / 16)
        with self.assertRaises(ValueError):
            encoding_weight(h, 0.0)

    @torch.no_grad()
    def test_same_initialization_no_teacher_and_fallback(self):
        ref = self.fresh("S0").base.base.state_dict()
        with patch("torch.load", side_effect=AssertionError("No checkpoint input")):
            for name in STAGES:
                model = self.fresh(name)
                self.assertIsNone(model.anchors)
                eligible = name in ("S4", "S5", "S6")
                self.assertEqual(model.adaptive, eligible)
                self.assertEqual(model.spec["format"], ADAPTIVE_FORMAT if eligible else FORMAT)
                self.assertEqual("lambda_floor" in model.spec, eligible)
                for key, x in model.base.base.state_dict().items():
                    self.assertTrue(torch.equal(ref[key], x))
        a = self.fresh("S3").eval()
        b = self.fresh("S5").eval()
        b.limits = {"rho": 1.0e6, "rho_diff": 1.0e6}
        pred, quality = self.apply(b)
        self.assertFalse(quality["trigger"])
        self.assertTrue(torch.equal(pred, self.apply(a)[0]))
        b.limits = {"rho": 1.0e-15, "rho_diff": 1.0e-15}
        expected, active = self.apply(b)
        self.assertTrue(active["trigger"])
        self.assertFalse(torch.equal(expected, pred))
        # Acquired-only interface. Do not let nonzero values on missing lines enter.
        y, m, c, r = self.batch["inputs"]
        self.batch["inputs"] = (y + (1 - m) * torch.randn_like(y), m, c, r)
        self.assertTrue(torch.equal(self.apply(b)[0], expected))
        self.batch["descriptor"]["mask"][0, 0, 0] = 1 - self.batch["descriptor"]["mask"][0, 0, 0]
        with self.assertRaises(ValueError):
            self.apply(b)

    def test_scratch_control_modes(self):
        for mode in (FLOOR_FORMAT, FORMAT):
            cfg = configure(fp32=True, floor_format=mode)
            model, spec, _ = build(cfg, "S4", CPU)
            self.assertFalse(model.adaptive)
            self.assertEqual(spec["format"], mode)
            self.assertEqual(model.lambda_floor, (0.05 if mode == FLOOR_FORMAT else 0.0,) * 8)

    def test_tvs_triangle_and_relative_lift(self):
        z = torch.randn(2, 4, 3, 9, 11, 2, dtype=torch.complex64)
        d = torch.randn_like(z[:, 1:].real)
        x0 = torch.randn_like(d)
        for steps in (1, 3, 8):

            def oracle(x, s, h):
                torch.testing.assert_close(x, torch.lerp(x0, d, h / steps), atol=2.0e-6, rtol=1.0e-5)
                return d, h + 1

            torch.testing.assert_close(euler(oracle, 0, x0, steps), d)
        out = lift(z, d)
        torch.testing.assert_close(out.abs(), z.abs())
        torch.testing.assert_close(pair(out), pair(z) * torch.exp(1j * d))
        with self.assertRaises(ValueError):
            euler(oracle, 0, x0, 0)

    @torch.no_grad()
    def test_chart_noise_identity_and_nonconstant_field(self):
        fm = PhaseMatching(width=8, steps=4).eval()
        z = torch.randn(2, 4, 3, 9, 11, 2, dtype=torch.complex64)
        adj = torch.randn_like(z)
        rates = torch.tensor([11.0, 42.0])
        venc = torch.full((2, 3), 130.0)
        noise = torch.randn_like(z[:, 1:].real)
        args = (z, adj, adj - z, rates, venc)
        first, path = fm(*args, noise=noise)
        torch.testing.assert_close(first, z)
        self.assertTrue(
            torch.isfinite(fm.matching_loss(path, torch.zeros_like(z), torch.tensor([0.0, 1.0])))
        )
        # A nonzero artificial readout avoids a vacuous test of the zero initial output.
        torch.nn.init.normal_(fm.cell.out.weight, std=0.01)
        a, _ = fm(*args, noise=noise)
        b, _ = fm(*args, noise=noise)
        c, _ = fm(*args, noise=-noise)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        rot = torch.exp(1j * torch.rand_like(z[:, :1].real))
        ar, _ = fm(rot * z, rot * adj, rot * (adj - z), rates, venc, noise=noise)
        torch.testing.assert_close(ar, rot * a, atol=3.0e-5, rtol=1.0e-5)

    @torch.no_grad()
    def test_portable_snapshot(self):
        model = self.fresh("S6").eval()
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "model.pt"
            torch.save(dict(experiment="S6", model_config=model.spec, model=model.state_dict()), file)
            loaded = ConditionFlow.load(file)
            self.assertTrue(torch.equal(self.apply(model)[0], self.apply(loaded)[0]))
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))

    def test_known_noise_fraction(self):
        b = self.batch
        x = perturb(b, 0.06, 4)
        back = x["inputs"][0] * x["scale"] / b["scale"]
        torch.testing.assert_close(
            (back - b["inputs"][0]).norm() / b["inputs"][0].norm(), torch.tensor(0.06)
        )
        for field in ("target", "full"):
            torch.testing.assert_close(
                b[field] * b["scale"], x[field] * x["scale"], atol=1.0e-6, rtol=1.0e-5
            )

    def test_loss_graph_without_updates(self):
        t = self.cfg["training"]
        criterion = criterion_for(t)
        for name in STAGES:
            with self.subTest(stage=name):
                net = self.fresh(name)
                if name in ("S4", "S5", "S6"):
                    net.limits = {"rho": 1.0e-15, "rho_diff": 1.0e-15}
                version = [p._version for p in net.parameters()]
                loss, _ = loss_step(net, self.batch, criterion, t, 1, 1, name != "S0")
                grads = torch.autograd.grad(loss, tuple(net.parameters()))
                self.assertTrue(torch.isfinite(loss) and all(torch.isfinite(g).all() for g in grads))
                self.assertEqual(version, [p._version for p in net.parameters()])
                self.assertTrue(all(p.grad is None for p in net.parameters()))


if __name__ == "__main__":
    unittest.main()
