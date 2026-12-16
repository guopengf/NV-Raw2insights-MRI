"""Check all variants plus interrupted/resumed vs uninterrupted on synthetic complex data."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
import trainer as tr
from cache import ChunkFrames
from report import report
from test_full import fixture as raw_fixture
from train_ablation import prepare
from windows import CaseFrames, atomic_save, sha256
from workflow import read_config

from experiments.paper.common.safety import OutputGuard


def fixture(root):
    torch.manual_seed(2323)
    coils = torch.randn(2, 3, 4, 3, dtype=torch.complex64)
    coils = coils / torch.linalg.vector_norm(coils, dim=0, keepdim=True)
    groups = {"train": [], "dev": []}
    for group, rates in (("train", [12, 25]), ("dev", [10, 30, 50])):
        path = root / (group + ".pt")
        masks = []
        for i, rate in enumerate(rates):
            mask = torch.zeros(3, 3, 4, dtype=torch.uint8)
            mask[:, 1, i] = 1
            mask[:, 0, 0] = 1
            masks.append(dict(R=rate, mask=mask, method="synthetic"))
        atomic_save(
            dict(
                full=torch.randn(4, 2, 3, 3, 4, 3, dtype=torch.complex64),
                coils=coils,
                roi=torch.ones(3, 4, 3),
                venc=torch.tensor([10.0, 20.0, 30.0]),
                masks=masks,
            ),
            path,
        )
        groups[group].append((group, path))
    return groups


def check_resume():
    cfg = read_config("scale")
    cfg["training"].update(epochs=2)
    device = torch.device("cpu")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        gs = fixture(root)
        for tag, ((cid, path),) in gs.items():
            tr.GUARD.json(
                root / (cid + ".json"),
                dict(
                    id=cid,
                    role=tag,
                    windows=[dict(file=path.name, sha256=sha256(path))],
                ),
            )
        gs["train"] *= 2
        sig = {"test": "paired"}
        for name in cfg["order"]:
            read = tr.CachedReader(root, device, 2)
            tr.run(root, cfg, gs, name, device, read, sig, pause_step=1)
            tr.run(root, cfg, gs, name, device, read, sig)
            assert json.loads((root / name / "done.json").read_text())["steps"] == 4
        tr.run(root / "check", cfg, gs, "B8F", device, read, sig)
        a, b = (
            torch.load(p / "B8F/last.pt", weights_only=True)["model"]
            for p in (root, root / "check")
        )
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
        tr.audit_attention(root, gs["dev"], device)
        print("CPU paired and resume checks passed")


class CacheChecks(unittest.TestCase):
    def test_resume(self):
        check_resume()

    def test_generate_cache_from_raw(self):
        cfg = read_config("quick")
        cfg["online_undersampling"]["methods"] = ["gaussian"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            case = raw_fixture(root, (4, 7, 1, 24, 84, 9))
            pairs = [("train", case)]
            roles = {"toy": "train"}
            spec = dict(config=cfg, roles=roles, estimated_bytes=1)
            dst = tr.GUARD.directory(root / "output")
            # A production cache needs 5 GiB of spare capacity. Only this tiny
            # synthetic fixture bypasses the free-space probe in small CI runners.
            with patch("cache.shutil.disk_usage") as space:
                space.return_value.free = 6 * 2**30
                gs = prepare(cfg, dst, pairs, roles, spec, 1)
            self.assertEqual(len(gs["train"]), 1)
            reader = tr.CachedReader(dst, torch.device("cpu"), 10)
            win = reader.load(gs["train"][0], "train")
            self.assertEqual(win["full"].shape, (1, 4, 1, 6, 24, 84, 8))
            self.assertEqual(len(win["masks"]), 10)
            self.assertEqual(prepare(cfg, dst, pairs, roles, spec, 1), gs)
            # Cached file replacement must fail even after the initial validation.
            with gs["train"][0][1].open("ab") as f:
                f.write(b"corruption")
            with self.assertRaises(RuntimeError):
                reader.load(gs["train"][0], "train")

    def test_guard_rejects_output_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "source"
            src.mkdir()
            guard = OutputGuard()
            guard.output_root = guard.directory(root / "run")
            (guard.output_root / "link").symlink_to(src, target_is_directory=True)
            with self.assertRaises(ValueError):
                guard.json(guard.output_root / "link" / "test.json", {})
            self.assertEqual(list(src.iterdir()), [])

    def test_pairing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = read_config("quick")
            for name, value in (("E0", 0.4), ("B8F", 0.3)):
                tr.GUARD.json(
                    root / name / "done.json",
                    dict(epoch=10, parameters=cfg["parameters"][name]),
                )
                for epoch in [8, 9, 10]:
                    rows = [
                        dict(
                            id=f"site_subject{i}_region",
                            window=str(i),
                            R=r,
                            ang_deg=10,
                            relerr=value,
                            nrmse=0.2,
                        )
                        for i in range(5)
                        for r in (10, 30, 50)
                    ]
                    tr.GUARD.json(
                        root / name / f"epoch_{epoch:02d}.json", dict(dev=rows)
                    )
            report(root, cfg)
            self.assertIn(
                "E0,B8F,relerr,5,0.1", (root / "subject_effects.csv").read_text()
            )
            tr.GUARD.json(root / "E0" / "epoch_10.json", dict(dev=rows[:-1]))
            with self.assertRaises(ValueError):
                report(root, cfg)

    def test_packed_read(self):
        rng = np.random.default_rng(12)
        data = rng.normal(size=(4, 7, 2, 5, 7, 13, 2)).astype("float32")
        data = data.view([("real", "<f4"), ("imag", "<f4")])[..., 0]
        ts, xs = np.array([5, 6, 0, 1]), np.arange(3, 11)
        plan = [(xs, ts, None, None)]
        with (
            tempfile.TemporaryDirectory() as tmp,
            h5py.File(Path(tmp) / "data.h5", "w") as h,
        ):
            for n, chunks in enumerate(((4, 7, 2, 3, 1, 1), (1, 1, 1, 2, 3, 13), None)):
                d = h.create_dataset(
                    str(n),
                    data=data,
                    chunks=chunks,
                    compression="gzip" if chunks else None,
                )
                ref = CaseFrames(d, plan, 55000).read(0, ts, xs)
                result = ChunkFrames(d, plan, 55000).read(0, ts, xs)
                np.testing.assert_array_equal(ref, result)


if __name__ == "__main__":
    unittest.main()
