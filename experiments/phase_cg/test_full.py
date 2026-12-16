"""Synthetic readout, full Train coverage, mask, and interruption checks without MRI data."""

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from full_data import FullReader, case_windows, plan_slabs
from trainer import make_net, run
from windows import sampler
from workflow import pick_variants, read_config, train_cases


class ToyMasks:
    def get(self, key, epoch, t, z, y):
        a = np.zeros((t, z, y), np.uint8)
        a[:, 1, 1] = 1
        a[np.arange(t), 0, (np.arange(t) + epoch) % y] = 1
        return a, dict(requested_R_grid=12, seed=epoch, method="fixture")


def fixture(root, shape=(4, 5, 2, 3, 4, 6)):
    rng = np.random.default_rng(24)
    for name, dims in (
        ("kdata_full", shape),
        ("coilmap", shape[2:]),
        ("segmask", shape[3:]),
    ):
        with h5py.File(root / (name + ".mat"), "w") as f:
            f[name] = (
                np.ones(dims)
                if name == "segmask"
                else (rng.normal(size=dims) + 1j * rng.normal(size=dims)).astype(
                    "complex64"
                )
            )
    (root / "params.csv").write_text(
        "VENC,venc_order,spatial_order,matrix_size\n90;110;145,AP;RL;HF,z;y;x,3;4;6\n"
    )
    files = {p.name: str(p) for p in root.iterdir() if p.is_file()}
    rows = [
        dict(
            size_bytes=Path(p).stat().st_size,
            shape=json.dumps(list(shape)),
            target_file="/toy/" + n,
        )
        for n, p in files.items()
    ]
    return dict(dataset_group="train", case_id="toy", files=files, rows=rows)


class FullChecks(unittest.TestCase):
    def test_profile_isolation(self):
        cfg = read_config("full")
        self.assertEqual(cfg["order"], ["B8F"])
        self.assertEqual(cfg["train_inventory"]["count"], 694)
        self.assertEqual(cfg["data"]["samples_per_case"], 8)
        self.assertNotIn("dev_windows", cfg["data"])
        with self.assertRaises(ValueError):
            train_cases([{"case_id": "toy", "dataset_group": "train"}], cfg)
        with self.assertRaises(ValueError):
            next(case_windows(cfg, {"dataset_group": "ordinary_test"}, 1, 0, None))
        self.assertEqual(pick_variants(cfg, ["E4", "E5_noA"]), ["B0", "B5"])
        self.assertEqual(read_config("quick")["role_counts"]["train"], 18)
        self.assertEqual(read_config("scale")["role_counts"]["train"], 555)
        for name in cfg["experiments"]:
            net, _, _ = make_net(cfg, name, torch.device("cpu"))
            self.assertEqual(
                len({id(stage.denoiser) for stage in net.base.cascades}), 8
            )
            self.assertEqual(net.steps, 30)

    def test_sampling_and_crops(self):
        cfg = read_config("full")
        shape = (4, 18, 2, 36, 112, 128)
        p = plan_slabs(cfg, "toy", shape, 1)
        q = plan_slabs(cfg, "toy", shape, 2)
        self.assertNotEqual(
            p[0][0].tolist() + p[0][1].tolist(), q[0][0].tolist() + q[0][1].tolist()
        )
        for xs, ts, _, _ in p:
            self.assertEqual((len(xs), len(ts)), (64, 6))
            self.assertTrue(max(xs) < 128 and max(ts) < 18)
        for method in ("gaussian", "uih", "pseudo", "pr4d"):
            cfg["online_undersampling"]["methods"] = [method]
            a, info = sampler(cfg).get("toy", 0, 18, 36, 112)
            b, _ = sampler(cfg).get("toy", 0, 18, 36, 112)
            self.assertEqual(info["method"], method)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.ndim, 2 if method == "uih" else 3)

    def test_online_read_and_exact_resume(self):
        cfg = read_config("full")
        cfg["training"].update(epochs=1)
        cfg["data"].update(samples_per_case=2, frames=3, x_slices=3)
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            case = fixture(root)
            gs = {"train": [case]}
            reader = FullReader(cfg, cpu)
            reader.sampling = ToyMasks()
            wins = list(case_windows(cfg, case, 1, 0, reader.sampling))
            restored = list(case_windows(cfg, case, 1, 1, reader.sampling))
            torch.testing.assert_close(wins[1]["full"], restored[0]["full"])
            xs, ts, _, _ = plan_slabs(cfg, "toy", (4, 5, 2, 3, 4, 6), 1)[0]
            with h5py.File(case["files"]["kdata_full.mat"], "r") as f:
                raw = torch.from_numpy(f["kdata_full"][...])
            fft = torch.fft
            spatial = fft.fftshift(
                fft.ifft(fft.ifftshift(raw, dim=-1), dim=-1, norm="ortho"), dim=-1
            )
            want = spatial[:, ts].permute(0, 2, 1, 3, 4, 5)[..., xs]
            torch.testing.assert_close(wins[0]["full"], want)
            sig = {"mode": "test_full"}
            run(root, cfg, gs, "B8F", cpu, reader, sig, pause_step=1)
            run(root, cfg, gs, "B8F", cpu, reader, sig)
            run(root / "control", cfg, gs, "B8F", cpu, reader, sig)
            a, b = [
                torch.load(p / "B8F/last.pt", weights_only=True)
                for p in (root, root / "control")
            ]
            self.assertEqual(a["step"], 2)
            self.assertTrue(
                all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
            )
            self.assertFalse((root / "B8F/best.pt").exists())
            self.assertTrue((root / "B8F/epoch_01.pt").exists())


if __name__ == "__main__":
    unittest.main()
