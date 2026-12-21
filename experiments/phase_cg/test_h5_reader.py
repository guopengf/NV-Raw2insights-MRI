"""The HDF5 store path of full_data must return the windows of the raw .mat path. Synthetic data only."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import torch
from scipy import fft
from full_data import FullReader, case_windows
from test_full import ToyMasks, fixture
from workflow import check_sources, read_config

from experiments.paper.common.distributed import size_buckets


def store(case, root):
    """A store laid out like scripts/tools/final_v2_h5.py writes it, from the fixture's raw files."""
    with h5py.File(case["files"]["kdata_full.mat"], "r") as f:
        raw = f["kdata_full"][...]
    with h5py.File(case["files"]["coilmap.mat"], "r") as f:
        coils = f["coilmap"][...]
    with h5py.File(case["files"]["segmask.mat"], "r") as f:
        roi = f["segmask"][...]
    hybrid = fft.fftshift(fft.ifft(fft.ifftshift(raw, axes=-1), axis=-1, norm="ortho"), axes=-1)  # [E,T,C,Z,Y,X]
    hybrid = hybrid.transpose(1, 5, 0, 2, 3, 4)  # [T,X,E,C,Z,Y]
    unit = (coils / np.sqrt((np.abs(coils) ** 2).sum(0, keepdims=True))).transpose(3, 0, 1, 2)  # [X,C,Z,Y]
    (root / "cases").mkdir()
    with h5py.File(root / "cases" / "toy.h5", "w") as f:
        f["hybrid/target"] = np.stack([hybrid.real, hybrid.imag], -1).astype(np.float32)
        f["coilmap"] = np.stack([unit.real, unit.imag], -1).astype(np.float32)
        f["coilmap"].attrs["layout"] = "shared"
        f["segmask"] = np.moveaxis(roi, -1, 0).astype(np.float32)  # [X,Z,Y]
        f.attrs["complete"] = True
        f.attrs["params_csv"] = Path(case["files"]["params.csv"]).read_text()


class StoreChecks(unittest.TestCase):
    def test_store_matches_raw(self):
        cfg = read_config("full")
        cfg["data"].update(samples_per_case=3, frames=3, x_slices=3)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "raw").mkdir()
            case = fixture(root / "raw")
            raw = list(case_windows(cfg, case, 2, 0, ToyMasks()))
            with mock.patch.dict(os.environ, {"FLOW_H5_ROOT": str(root)}):
                with self.assertRaises(FileNotFoundError):
                    check_sources([case])
                store(case, root)
                check_sources([case])
                got = list(case_windows(cfg, case, 2, 0, ToyMasks()))
                later = list(case_windows(cfg, case, 2, 2, ToyMasks()))
            self.assertEqual(len(got), 3)
            for a, b in zip(raw + raw[2:], got + later):
                for name in ("full", "coils", "venc"):
                    self.assertEqual(a[name].shape, b[name].shape)
                    self.assertEqual(a[name].dtype, b[name].dtype)
                    torch.testing.assert_close(a[name], b[name], rtol=0, atol=1e-6)
                self.assertTrue(torch.equal(a["roi"], b["roi"]))
                self.assertTrue(torch.equal(a["masks"][0]["mask"], b["masks"][0]["mask"]))
                self.assertEqual((a["xs"].tolist(), a["ts"].tolist(), a["nt"]), (b["xs"].tolist(), b["ts"].tolist(), b["nt"]))

    def test_store_serves_the_condition_readers(self):
        """The window range (stop) and the per-scan acquisition mask match the raw path."""
        cfg = read_config("full")
        cfg["data"].update(samples_per_case=3, frames=3, x_slices=3, acquisition_context=True)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "raw").mkdir()
            case = fixture(root / "raw")
            raw = list(case_windows(cfg, case, 2, 0, ToyMasks(), stop=2)) + list(case_windows(cfg, case, 2, 2, ToyMasks()))
            store(case, root)
            with mock.patch.dict(os.environ, {"FLOW_H5_ROOT": str(root)}):
                head = list(case_windows(cfg, case, 2, 0, ToyMasks(), stop=2))
                tail = list(case_windows(cfg, case, 2, 2, ToyMasks()))
            self.assertEqual((len(raw), len(head), len(tail)), (3, 2, 1))
            for a, b in zip(raw, head + tail):
                self.assertEqual(a["ts"].tolist(), b["ts"].tolist())
                torch.testing.assert_close(a["full"], b["full"], rtol=0, atol=1e-6)
                scan = b["acquired_mask"]
                self.assertEqual(scan.shape, (b["nt"], *b["masks"][0]["mask"].shape[-2:]))
                self.assertTrue(np.array_equal(a["acquired_mask"], scan))
                self.assertTrue(np.array_equal(scan[b["ts"]].astype(np.uint8), b["masks"][0]["mask"].numpy()))

    def test_rank_shares_cover_the_cohort(self):
        cfg = read_config("full")
        rows = lambda c, z: [dict(target_file=f"/c{c}/kdata_full.mat", shape=f"[4,8,{c % 3 + 2},{z},9,12]")]
        cases = [dict(case_id=f"c{i}", rows=rows(i, 3 + i % 5)) for i in range(21)]
        world, seen = 4, []
        for rank in range(world):
            reader = FullReader.__new__(FullReader)
            reader.cfg, reader.world, reader.rank, reader.sampling = cfg, world, rank, None
            with mock.patch("full_data.case_windows", lambda cfg, case, *a: iter([case["case_id"]])):
                seen.append([key for key, _ in reader._stream(cases, 2026, 3, 0)])
        # every rank reads ceil(21 / 4) cases, the union is the whole cohort, and only the padding repeats
        self.assertEqual({len(s) for s in seen}, {6})
        flat = [k for s in seen for k in s]
        self.assertEqual(set(flat), {c["case_id"] for c in cases})
        self.assertEqual(len(flat) - len(set(flat)), 3)
        self.assertEqual(len(size_buckets(cases, lambda c: 0, world, 8, np.random.default_rng(0))), 24)


if __name__ == "__main__":
    unittest.main()
