"""Streaming Train reader. One acquisition pattern per case/epoch, new slabs each epoch."""

import hashlib
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
from windows import (
    CaseFrames,
    as_complex,
    make_batch,
    read_params,
    sampler,
    shape_for,
    stats,
)

from experiments.paper.common.distributed import size_buckets
from experiments.paper.common.manifest import parse_params


def h5_store(case):
    """FLOW_H5_ROOT reads the converted store of scripts/tools/final_v2_h5.py instead of the raw .mat files."""
    root = os.getenv("FLOW_H5_ROOT")
    return Path(root) / "cases" / f"{case['case_id']}.h5" if root else None


def plan_slabs(cfg, key, shape, epoch):
    """Random contiguous x crops and cyclic cardiac crops, independent of worker order."""
    _, nt, _, _, _, nx = shape
    data = cfg["data"]
    width, frames, count = data["x_slices"], data["frames"], data["samples_per_case"]
    if not (0 < width <= nx and 0 < frames <= nt and count > 0):
        raise ValueError(f"Invalid window settings for {key}")
    seed = hashlib.sha256(f"{cfg['seed']}/{key}/{epoch}/full".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:16], "little"))
    phase = int(rng.integers(nt))
    return [
        (
            np.arange(width) + rng.integers(nx - width + 1),
            (np.arange(frames) + phase + i * nt // count) % nt
            if not data.get("open_time", False)
            else np.arange(frames) + (phase + i * nt // count) % (nt - frames + 1),
            None,
            None,
        )
        for i in range(count)
    ]


def case_windows(cfg, case, epoch, skip, sampling, *, stop=None, frame_reader=CaseFrames):
    if case["dataset_group"] != "train":
        raise ValueError("Only original Train records are eligible")
    key = case["case_id"]
    store = h5_store(case)
    if store is not None:
        # frame_reader only bounds raw .mat reads; the store is read one frame at a time anyway
        yield from h5_windows(cfg, case, epoch, skip, sampling, store, stop)
        return
    paths = case["files"]
    before = stats(case)
    params = read_params(paths["params.csv"])
    venc = torch.tensor(
        [float(v) for v in params["VENC"].split(";")], dtype=torch.float32
    )
    if not torch.isfinite(venc).all() or not (venc > 0).all():
        raise ValueError(f"Invalid VENC in {key}")
    with h5py.File(paths["segmask.mat"], "r") as f:
        roi = f["segmask"][...] > 0.5
    with h5py.File(paths["coilmap.mat"], "r") as f:
        coils = as_complex(f["coilmap"][...])
    with h5py.File(paths["kdata_full.mat"], "r", rdcc_nbytes=64 * 1024**2) as f:
        raw = f["kdata_full"]
        e, nt, c, z, y, nx = raw.shape
        if (
            e != 4
            or list(raw.shape) != shape_for(case)
            or coils.shape != (c, z, y, nx)
            or roi.shape != (z, y, nx)
        ):
            raise ValueError(f"Invalid k-space, coil or ROI shape in {key}")
        plans = plan_slabs(cfg, key, raw.shape, epoch)[skip:stop]
        frames = frame_reader(raw, plans, cfg["data"]["case_cache_mib"] * 1024**2)
        pattern, info = sampling.get(key, epoch - 1, nt, z, y)
        context = None
        if cfg["data"].get("acquisition_context"):
            # Sampler output is read-only. Own one CPU mask per scan, including
            # the static UIH case, and share it across the consecutive windows.
            context = np.broadcast_to(pattern, (nt, z, y)).copy()
        for i, (xs, ts, _, _) in enumerate(plans):
            sub = (
                np.broadcast_to(pattern, (len(ts), z, y))
                if pattern.ndim == 2
                else pattern[ts]
            )
            maps = torch.from_numpy(np.take(coils, xs, axis=-1))
            maps = maps / torch.linalg.vector_norm(maps, dim=0, keepdim=True).clamp_min(
                1e-8
            )
            full = torch.from_numpy(frames.read(i, ts, xs)).permute(0, 2, 1, 4, 5, 3)
            if not torch.isfinite(full).all() or not torch.isfinite(maps).all():
                raise ValueError(f"Nonfinite input in {key}")
            mask = dict(
                mask=torch.from_numpy(sub.astype(np.uint8)),
                R=float(info["requested_R_grid"]),
                seed=int(info["seed"]),
                method=info["method"],
            )
            win = dict(
                full=full,
                coils=maps,
                venc=venc,
                roi=torch.from_numpy(np.take(roi, xs, axis=-1)),
                masks=[mask],
                xs=xs, ts=ts, nt=nt,
            )
            if context is not None:
                win["acquired_mask"] = context
            yield win
            del full, maps, win
    if before != stats(case):
        raise RuntimeError(f"Source changed while reading {key}")


def h5_windows(cfg, case, epoch, skip, sampling, path, stop=None):
    """The windows of case_windows, read from hybrid/target [T,X,E,C,Z,Y,2] (kx already inverse-transformed)."""
    key = case["case_id"]
    before = path.stat()
    with h5py.File(path, "r") as f:
        target, stored_maps = f["hybrid/target"], f["coilmap"]
        nt, nx, e, c, z, y, _ = target.shape
        if (
            not f.attrs.get("complete", False)
            or e != 4
            or [e, nt, c, z, y, nx] != shape_for(case)
            or stored_maps.attrs["layout"] != "shared"
            or stored_maps.shape != (nx, c, z, y, 2)
            or f["segmask"].shape != (nx, z, y)
        ):
            raise ValueError(f"Invalid k-space, coil or ROI shape in {key}")
        params = parse_params(f.attrs["params_csv"], path)
        venc = torch.tensor(
            [float(v) for v in params["VENC"].split(";")], dtype=torch.float32
        )
        if not torch.isfinite(venc).all() or not (venc > 0).all():
            raise ValueError(f"Invalid VENC in {key}")
        roi = f["segmask"][...] > 0.5  # [X,Z,Y]
        plans = plan_slabs(cfg, key, (e, nt, c, z, y, nx), epoch)[skip:stop]
        pattern, info = sampling.get(key, epoch - 1, nt, z, y)
        context = None
        if cfg["data"].get("acquisition_context"):
            context = np.broadcast_to(pattern, (nt, z, y)).copy()  # one mask per scan, as in case_windows
        for xs, ts, _, _ in plans:
            sub = (
                np.broadcast_to(pattern, (len(ts), z, y))
                if pattern.ndim == 2
                else pattern[ts]
            )
            lo, hi = int(xs[0]), int(xs[-1]) + 1  # plan_slabs crops contiguous x
            block = stored_maps[lo:hi]  # [W,C,Z,Y,2]
            maps = torch.from_numpy(
                np.ascontiguousarray((block[..., 0] + 1j * block[..., 1]).astype(np.complex64).transpose(1, 2, 3, 0))
            )
            maps = maps / torch.linalg.vector_norm(maps, dim=0, keepdim=True).clamp_min(
                1e-8
            )
            full = np.empty((e, len(ts), c, len(xs), z, y), dtype=np.complex64)
            for i, t in enumerate(ts):
                block = target[int(t), lo:hi]  # [W,E,C,Z,Y,2]
                full[:, i] = (block[..., 0] + 1j * block[..., 1]).transpose(1, 2, 0, 3, 4)
            full = torch.from_numpy(full).permute(0, 2, 1, 4, 5, 3)
            if not torch.isfinite(full).all() or not torch.isfinite(maps).all():
                raise ValueError(f"Nonfinite input in {key}")
            mask = dict(
                mask=torch.from_numpy(sub.astype(np.uint8)),
                R=float(info["requested_R_grid"]),
                seed=int(info["seed"]),
                method=info["method"],
            )
            win = dict(
                full=full,
                coils=maps,
                venc=venc,
                roi=torch.from_numpy(np.ascontiguousarray(roi[lo:hi].transpose(1, 2, 0))),
                masks=[mask],
                xs=xs, ts=ts, nt=nt,
            )
            if context is not None:
                win["acquired_mask"] = context
            yield win
            del full, maps, win
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Source changed while reading {key}")


class FullReader:
    """Keep case windows contiguous for I/O. Prefetch one CPU window without a disk cache."""

    def __init__(self, cfg, device, world=1, rank=0):
        self.cfg = cfg
        self.device = device
        self.world, self.rank = world, rank
        self.sampling = sampler(cfg)

    def _stream(self, group, seed, epoch, skip):
        cases = list(group)
        random.Random(seed + epoch).shuffle(cases)
        if self.world > 1:
            # torchrun: every rank derives the same order; a step holds cases of similar size because all ranks
            # wait for the slowest one. The order is padded from its head, so each rank reads the same count.
            cost = lambda c: int(np.prod(shape_for(c)[2:5]))
            order = size_buckets(cases, cost, self.world, 8, np.random.default_rng(seed + epoch))
            cases = order[self.rank::self.world]
        first, offset = divmod(skip, self.cfg["data"]["samples_per_case"])
        for case in cases[first:]:
            for win in case_windows(self.cfg, case, epoch, offset, self.sampling):
                yield case["case_id"], win
            offset = 0

    def train_batches(self, group, seed, epoch, skip, use_cut):
        stream = self._stream(group, seed, epoch, skip)
        try:
            with ThreadPoolExecutor(1) as workers:
                future = workers.submit(next, stream, None)
                while (item := future.result()) is not None:
                    key, win = item
                    future = workers.submit(next, stream, None)
                    for name in ("full", "coils", "venc", "roi"):
                        win[name] = win[name].unsqueeze(0).to(self.device)
                    batch = make_batch(win, 0, use_cut)
                    if "acquired_mask" in win:
                        batch.update(acquired_mask=win["acquired_mask"], times=win["ts"].tolist())
                    yield key, batch
                    del item, win, batch
        finally:
            stream.close()
