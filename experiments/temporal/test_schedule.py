"""Regression tests for time intervention, observation isolation, splits and optimizer resume."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch
from audit import describe, membership, PROXIES
from evaluation import choose
from observations import verify_encoding
from network import Grid, TimeKernel
from test_temporal import CPU, cfg, sample
from transfer import construct, restore
from trainer import run
from schedule import blocks, from_hybrid, grid_trials
from model import make_sense_ops


class Synthetic:
    def __init__(self):
        self.batch = sample()
        y, m, s, _, _ = self.batch["inputs"]
        _, fh = make_sense_ops(s, decouple_readout=True)
        k = y + torch.randn_like(y) * (1 - m)
        self.batch.update(
            target=fh(k), coils=s, mask=m, full=k, roi=torch.ones(1, *y.shape[-3:])
        )

    def train_batches(self, group, seed, epoch, skip, use_cut):
        for item in group[skip:]:
            yield item, self.batch


class SchedulingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_coverage(self):
        for n in range(1, 40):
            for mode, length in [
                ("legacy", 6),
                ("tile", 6),
                ("overlap", 6),
                ("long", 12),
                ("full", 0),
            ]:
                seen = []
                for ids, keep in blocks(n, length, mode):
                    if mode != "legacy":
                        self.assertTrue((np.diff(ids) > 0).all())
                    self.assertLessEqual(len(ids), length or n)
                    seen.extend(ids[keep])
                self.assertListEqual(list(range(n)), seen)
        for n in range(12, 41):
            g = grid_trials(n, 6)
            for ids, targets in g.values():
                self.assertTrue(set(targets) <= set(ids) <= set(range(n)))
            np.testing.assert_array_equal(g["decimated"][1], g["native"][1])
            np.testing.assert_array_equal(g["near"][1], g["spaced"][1])
            np.testing.assert_array_equal(g["wrong_time"][0], g["spaced"][0])

    def test_calibrated_interval_and_seam(self):
        ids = torch.tensor([6, 7, 0, 1])
        g = Grid.make(8, CPU, dict(complete_cycle=True))
        k = TimeKernel("table", 2, 8, 2)
        with torch.no_grad():
            k.table.weight.fill_(1.0)
        w = k(g, ids, torch.arange(4), 2)
        self.assertTrue(torch.isfinite(w).all())
        torch.testing.assert_close(w[:, 0, 1:3], torch.full((2, 2), 0.5))
        torch.testing.assert_close(w.sum(-1), torch.zeros(2, 4))
        gt = Grid.make(8, CPU, dict(frame_times_ms=[0, 10, 30, 70, 90, 100, 120, 130]))
        x = k(gt, torch.arange(8), torch.tensor([1]), 1)
        self.assertAlmostEqual(x[0, 0, 2].item() / x[0, 0, 0].item(), 3.0, 5)

    def test_drop_frames_cannot_leak(self):
        n = 20
        rng = np.random.default_rng(4)
        hybrid = rng.normal(size=(4, n, 1, 3, 6, 7)).astype(np.complex64)
        coils = np.ones((1, 3, 6, 7), np.complex64)
        mask = rng.uniform(size=(n, 6, 7)) > 0.4
        alt = hybrid.copy()
        alt[:, 1::2] = np.nan
        alt = np.where(mask[None, :, None, None], alt, np.nan)
        net = construct(cfg(), "joint", CPU)[0].eval()
        avail = np.arange(0, n, 2)

        def measured(data):
            s = from_hybrid(data, coils, mask, [120] * 3, 50, Grid.make(n, CPU))
            return s.batch(net, avail[1:7], avail, CPU, s.common_scale(avail))

        x, y = measured(hybrid), measured(alt)
        self.assertEqual(x["scale"], y["scale"])
        for a, b in zip(x["inputs"][:4], y["inputs"][:4]):
            torch.testing.assert_close(a, b)
        q, p = x["inputs"][-1], y["inputs"][-1]
        torch.testing.assert_close(q.low, p.low)
        self.assertEqual(q.low.shape[2], len(avail))
        self.assertTrue(torch.isfinite(p.low).all())
        self.assertEqual(q.grid.nt, n)
        torch.testing.assert_close(p.local, torch.tensor(avail[1:7]))

    def test_roles_and_order(self):
        m = dict(
            VENC="90;120;150",
            venc_order="AP;LR;HF",
            TR="12",
            TE="3",
            resolution="2;2;2",
        )
        np.testing.assert_array_equal(verify_encoding(m), [90, 120, 150])
        for order in ["AP;PA;HF", "AP;HF;RL;LR", "XX;LR;HF"]:
            with self.assertRaises(ValueError):
                verify_encoding(dict(m, venc_order=order))
        a = {
            "case_id": "Center1_P1_Aorta_02",
            "dataset_group": "train",
            "rows": [{"target_file": "test/kdata_full.mat", "shape": "[4,8,2,6,7,8]"}],
        }
        b = dict(a, case_id="Center1_P3_Aorta", dataset_group="ordinary_test")
        detail = describe(a, m)
        self.assertEqual((detail["anatomy"], detail["sequence"]), ("Aorta", "short"))
        self.assertEqual(
            membership(detail, {x: set() for x in PROXIES})["protocol_proxy_in_Train"],
            "unknown",
        )
        args = SimpleNamespace(action="probe", limit=None, frames_from=0, case=None)
        self.assertEqual(choose(args, [("dev", a)], [a, b]), [a])
        args.case = [b["case_id"]]
        with self.assertRaises(ValueError):
            choose(args, [("dev", a)], [a, b])

    def test_frozen_backbone_scope(self):
        c = cfg()
        c["training"]["freeze_backbone"] = True
        for name, expected in (
            ("velocity", 32), ("discrete", 8304), ("index", 9904),
            ("index_T", 9904), ("inr", 9904),
        ):
            net, _, count = construct(c, name, CPU)
            self.assertEqual(count, expected)
            self.assertFalse(net.base.training)
            for key, param in net.named_parameters():
                self.assertEqual(param.requires_grad, not key.startswith("base."), key)
        for name in ("continue", "cut"):
            with self.assertRaisesRegex(ValueError, "no trainable additions"):
                construct(c, name, CPU)

    def test_frozen_inr_updates_only_additions_after_resume(self):
        c = cfg()
        c["experiments"]["inr"] = [False, False, True]
        c["training"].update(
            c["temporal"]["finetune"], epochs=1, snapshot_interval=1,
            freeze_backbone=True, weight_decay=0.0,
        )
        reader = Synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            net = construct(cfg(), "inr", CPU)[0]
            with torch.no_grad():
                for stage in net.base.cascades:
                    torch.nn.init.normal_(stage.denoiser.tail.weight, std=0.002)
            teacher = root / "teacher.pt"
            torch.save({"model": net.base.state_dict()}, teacher)

            def factory(config, name, device, initialize):
                return construct(config, name, device, initialize, teacher)

            def train(pause):
                run(root, c, {"train": ["a", "b"]}, "inr", CPU, reader,
                    {"unit": "frozen"}, pause_step=pause, factory=factory)
                return torch.load(root / "inr" / "last.pt", map_location="cpu", weights_only=True)

            first = train(1)
            last = train(None)
            self.assertEqual(last["step"], 2)
            for k, reference in net.base.state_dict().items():
                self.assertTrue(torch.equal(last["model"]["base." + k], reference), k)
            self.assertEqual(len(last["optimizer"]["param_groups"]), 1)
            group = last["optimizer"]["param_groups"][0]
            self.assertEqual(group["initial_lr"], c["training"]["new_lr"])
            states = last["optimizer"]["state"].values()
            self.assertEqual(sum(s["exp_avg"].numel() for s in states), 9904)
            for prefix in ("up.", "kernels.", "down.", "logit", "flow_gain"):
                self.assertTrue(any(
                    not torch.equal(v, first["model"][k])
                    for k, v in last["model"].items() if k.startswith(prefix)
                ), prefix)

    def test_interrupted_joint_identical(self):
        c = cfg()
        c["experiments"]["joint"] = [False, False, True]
        c["training"].update(c["temporal"]["finetune"], epochs=1, snapshot_interval=1)
        cohort = {"train": ["a", "b"]}
        sig = {"unit": "resume"}
        reader = Synthetic()

        def factory(config, name, device, initialize):
            net, opts, count = construct(config, name, device, False)
            if initialize:
                with torch.no_grad():
                    for stage in net.base.cascades:
                        torch.nn.init.normal_(stage.denoiser.tail.weight, std=0.002)
            return net, opts, count

        with tempfile.TemporaryDirectory() as tmp:

            def fit(folder, pause=None):
                root = Path(tmp) / folder
                run(
                    root,
                    c,
                    cohort,
                    "joint",
                    CPU,
                    reader,
                    sig,
                    pause_step=pause,
                    factory=factory,
                )
                return root / "joint" / "last.pt"

            ref = fit("whole")
            fit("resumed", 1)
            actual = fit("resumed")
            left, right = [
                torch.load(p, map_location="cpu", weights_only=True)
                for p in (ref, actual)
            ]
            self.assertEqual(right["step"], 2)
            self.assertEqual(len(right["optimizer"]["param_groups"]), 2)
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
            with self.assertRaises(ValueError):
                restore(c, "joint", CPU, actual, {"unit": "other"})
            with self.assertRaises(ValueError):
                restore(c, "inr", CPU, actual, sig)


if __name__ == "__main__":
    unittest.main()
