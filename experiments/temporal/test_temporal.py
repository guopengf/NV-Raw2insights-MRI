import json
import tempfile
import unittest
from pathlib import Path

import torch
from model import make_sense_ops, coordinates
from trainer import forward
from workflow import read_config
from velocity_cg import relative_venc, velocity_rows, velocity_metric, correction
from setup_run import CONFIG
from transfer import construct, load_teacher
from observations import add_info, central_adjoint, crop_slices, selected
from network import Grid, TimeKernel, mix, resample
from utils.sense import centered_fftn

CPU = torch.device("cpu")


def cfg():
    c = read_config("quick")
    c["temporal"] = json.loads((CONFIG / "experiments.json").read_text())
    return c


def sample():
    torch.manual_seed(712)
    y = torch.randn(1, 4, 2, 8, 5, 6, 3, dtype=torch.complex64)
    mask = (torch.rand(8, 5, 6) > 0.45).float()
    mask[:, 2, 3] = 1
    y = selected(y, mask[None, None, None, :, :, :, None])
    coils = torch.randn(1, 2, 5, 6, 3, dtype=y.dtype)
    coils = coils / coils.norm(dim=1, keepdim=True)
    z, t = crop_slices(5, 6, 2)
    low, quality = central_adjoint(y[..., z, t, :], mask[:, z, t], coils)
    batch = dict(
        inputs=(
            y[:, :, :, 1:7],
            mask[None, None, None, 1:7, :, :, None],
            coils,
            torch.tensor([30.0]),
        ),
        venc=torch.tensor([[120.0, 140.0, 160.0]]),
        scale=1.0,
    )
    return add_info(batch, Grid.make(8, "cpu"), range(1, 7), range(8), low, quality)


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_intervals_and_wrap(self):
        grid = Grid.make(20, "cpu")
        self.assertAlmostEqual(float(grid.time[5] - grid.time[3]), 0.1, places=6)
        ids = torch.arange(6)
        k = TimeKernel("inr", 4, 8, 2)
        a = k(grid, ids, ids, 2)
        b = k(grid, ids * 2, ids, 2)
        self.assertFalse(torch.allclose(a, b))
        self.assertTrue(torch.allclose(a, k(grid, ids + 10, ids, 2), atol=2e-7))
        self.assertLess(mix(a, torch.ones(1, 4, 6, 2, 2, 3)).abs().max(), 1e-6)
        self.assertEqual(a[:, 0, -1].abs().sum(), 0)
        g = Grid.make(6, "cpu", dict(complete_cycle=True))
        self.assertGreater(k(g, ids, ids, 2)[:, 0, -1].abs().sum(), 0)
        index = TimeKernel("index", 4, 8, 2)
        torch.testing.assert_close(
            index(grid, ids, ids, 2), index(grid, ids * 2, ids, 2)
        )
        with self.assertRaises(ValueError):
            Grid.make(6, "cpu", policy="physical")
        with self.assertRaises(ValueError):
            Grid.make(3, "cpu", {"frame_times_ms": [1, 1, 2]})
        with self.assertRaises(ValueError):
            Grid.make(
                3,
                "cpu",
                {
                    "frame_times_ms": [0, 20, 40],
                    "period_ms": 20,
                    "complete_cycle": True,
                },
            )
        g = Grid.make(3, "cpu", dict(frame_times_ms=[100, 220, 250]))
        torch.testing.assert_close(g.time, torch.tensor([0, 0.12, 0.15]))
        with self.assertRaises(ValueError):
            add_info({"inputs": (g.time,)}, g, [2, 0])

    def test_masked_central_data(self):
        maps = torch.ones(1, 1, 6, 7, 2, dtype=torch.complex64)
        z, y = crop_slices(6, 7, 2)
        raw = centered_fftn(
            torch.ones(1, 4, 1, 3, 6, 7, 2, dtype=maps.dtype), (-3, -2)
        )[..., z, y, :]
        m = torch.zeros(3, *raw.shape[4:6])
        m[:, m.shape[-2] // 2, m.shape[-1] // 2] = 1
        low, conf = central_adjoint(raw, m, maps)
        torch.testing.assert_close(low, torch.ones_like(low))
        po = raw.masked_fill(~m[None, None, None, :, :, :, None].bool(), float("nan"))
        torch.testing.assert_close(low, central_adjoint(po, m, maps)[0])
        self.assertTrue(torch.isfinite(conf).all())
        self.assertEqual(resample(low, (6, 7)).shape, (1, 4, 3, 6, 7, 2))
        self.assertEqual(central_adjoint(po, m * 0, maps)[0].abs().sum(), 0)
        q = raw.clone()
        q[:, :, :, 2] *= 3
        changed = central_adjoint(q, m, maps)[0]
        torch.testing.assert_close(low[:, :, :2], changed[:, :, :2])
        self.assertGreater((low - changed).abs().max(), 0)

    def test_strict(self):
        c = cfg()
        net = construct(c, "joint", CPU)[0]
        raw = net.base.state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "ck.pt"
            for wrong in [
                dict(list(raw.items())[1:]),
                dict(raw, extra=torch.zeros(1)),
                {**raw, next(iter(raw)): torch.zeros(2)},
            ]:
                torch.save(dict(model=wrong), file)
                with self.assertRaises(ValueError):
                    load_teacher(net, file)
            torch.save(dict(model=raw, encoding_layout="reversed"), file)
            with self.assertRaises(ValueError):
                load_teacher(net, file)
            torch.save(dict(model=raw), file)
            self.assertEqual(load_teacher(net, file)["strict_keys"], 136)

    def test_all_variants_noop(self):
        b = sample()
        c = cfg()
        base = construct(c, "continue", CPU)[0].eval()
        # Also exercise nonzero tails before checking feature-preserving initialization.
        for stage in base.base.cascades:
            torch.nn.init.normal_(stage.denoiser.tail.weight, std=0.003)
        with torch.no_grad():
            pred = base(*b["inputs"][:4])
            for name, v in c["temporal"]["variants"].items():
                net = construct(c, name, CPU)[0].eval()
                net.base.load_state_dict(base.base.state_dict(), strict=True)
                inp = b if v.get("D") or v.get("E") else dict(b, inputs=b["inputs"][:4])
                out = forward(net, inp)
                for a, x in zip(out, pred):
                    torch.testing.assert_close(a, x, atol=0, rtol=0, msg=name)

    def test_gradients_and_metric(self):
        c = cfg()
        b = sample()
        for name in ("joint", "discrete", "cycle"):
            net = construct(c, name, CPU)[0].train()
            for stage in net.base.cascades:
                torch.nn.init.normal_(stage.denoiser.tail.weight, std=0.002)
            opt = torch.optim.Adam(net.parameters(), lr=0.0005)
            for j in range(2):
                opt.zero_grad()
                out = forward(net, b)[-1]
                self.assertEqual(tuple(out.shape), (1, 4, 6, 5, 6, 3))
                self.assertTrue(torch.isfinite(out).all())
                (out.abs() - 1).square().mean().backward()
                for key, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, key)
                    self.assertTrue(torch.isfinite(p.grad).all(), key)
                    if (
                        key.startswith(("up.", "condition."))
                        or j
                        and key.startswith(("kernels.", "down.", "cycle."))
                    ):
                        self.assertGreater(p.grad.abs().sum(), 0, key)
                opt.step()
            # New features must actually influence the prior after training.
            with torch.no_grad():
                no_temporal = net._unroll(*b["inputs"][:4], b["venc"])[-1]
                self.assertGreater((forward(net, b)[-1] - no_temporal).abs().max(), 0)
        z = out.detach()
        frame = coordinates(z)
        v = relative_venc(b["venc"], z)
        rows = velocity_rows(frame, v)
        f, fh = make_sense_ops(b["inputs"][2], decouple_readout=True)
        delta = correction(frame, v, 0.05, torch.tensor(-1.0))

        def lhs(h):
            return fh(b["inputs"][1] * f(h)) + 0.1 * (
                h + delta * velocity_metric(frame[0], rows, h)
            )

        u, w = torch.randn_like(z), torch.randn_like(z)

        def dot(a, b):
            return (a.conj() * b).real.sum()

        torch.testing.assert_close(
            dot(u, lhs(w)), dot(lhs(u), w), rtol=1e-4, atol=0.0003
        )
        self.assertGreaterEqual(dot(u, lhs(u)), 0.025 * dot(u, u))
        self.assertLess(velocity_metric(frame[0], rows, z).abs().max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
