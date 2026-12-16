"""Acquisition-only features. Sampling is applied before any coil combination."""

import hashlib
import json
import math
import random

import h5py
import numpy as np
import torch
from scipy import fft
from full_data import case_windows
from windows import (
    GUARD,
    as_complex,
    atomic_save,
    make_batch,
    read_params,
    read_window,
    sampler,
    sha256,
    shape_for,
    stats,
)
from network import Context, Grid, resample
from utils.sense import centered_ifftn


def crop_slices(z, y, factor):
    def span(n):
        m = min(n, max(3, math.ceil(n / factor)))
        start = n // 2 - m // 2
        return slice(start, start + m)

    return span(z), span(y)


def selected(data, mask):
    """Selection by where also excludes NaN sentinel values at missing points."""
    return torch.where(mask.bool(), data, 0.0)


def central_adjoint(samples, pattern, maps):
    """Inputs [1,4,C,S,z,y,X], [S,z,y], [1,C,Z,Y,X]. Unscaled hybrid-x."""
    if (
        samples.shape[:2] != (1, 4)
        or samples.shape[2] != maps.shape[1]
        or samples.shape[-1] != maps.shape[-1]
        or tuple(samples.shape[3:6]) != tuple(pattern.shape)
    ):
        raise ValueError("Inconsistent central acquisition")
    if not bool(((pattern == 0) | (pattern == 1)).all()):
        raise ValueError("Expected binary samples")
    m = pattern.float()
    samples = selected(samples, m[None, None, None, :, :, :, None])
    area = math.prod(maps.shape[2:4])
    small = math.prod(m.shape[-2:])
    # Centered unitary transform of a cropped constant image needs sqrt(n_small/n_native).
    coils = resample(maps, m.shape[1:])
    coils = coils / torch.linalg.vector_norm(coils, dim=1, keepdim=True).clamp_min(1e-8)
    img = centered_ifftn(samples, (-3, -2))
    z = (img * coils[:, None, :, None].conj()).sum(2) * math.sqrt(small / area)
    coverage = m.mean((-2, -1), keepdim=True).expand_as(m)
    psf = centered_ifftn(m.to(torch.complex64), (-2, -1)).abs()
    psf = psf / psf.amax((-2, -1), keepdim=True).clamp_min(1e-8)
    quality = torch.stack([coverage, psf], 0)[None, ..., None]
    if not torch.isfinite(z).all():
        raise FloatingPointError("Corrupt measured samples or maps")
    return z, quality


def observed_center(case, indices, xs, spans, mask):
    """HDF5 simulation only. Use the same mask before IFFT; no target or ROI input."""
    if case["dataset_group"] != "train":
        raise ValueError("Only Train can enter the training feature cache")
    zs, ys = spans
    with h5py.File(case["files"]["kdata_full.mat"], "r") as f:
        d = f["kdata_full"]
        if list(d.shape) != shape_for(case):
            raise ValueError("Shape changed")
        # Read central frequencies only. Bound temporary memory if T or kx is large.
        e, nt, c, _, _, nx = d.shape
        shape = (e, len(indices), c, *mask.shape[-2:], len(xs))
        output = np.empty(shape, np.complex64)
        cap = max(1, (192 * 1024**2) // (e * c * math.prod(mask.shape[-2:]) * nx * 8))
        for i in range(0, len(indices), cap):
            ids = indices[i : i + cap]
            idx = (
                slice(int(ids[0]), int(ids[-1]) + 1)
                if np.all(np.diff(ids) == 1)
                else ids.tolist()
            )
            block = as_complex(d[:, idx, :, zs, ys, :])
            block = np.where(mask[None, i : i + len(ids), None, :, :, None], block, 0)
            projected = fft.fftshift(
                fft.ifft(fft.ifftshift(block, axes=-1), axis=-1, norm="ortho"), axes=-1
            )
            output[:, i : i + len(ids)] = np.take(projected, xs, axis=-1)
    return torch.from_numpy(output).transpose(1, 2).unsqueeze(0)


def verify_encoding(meta):
    directions = meta["venc_order"].split(";")
    values = np.array(list(map(float, meta["VENC"].split(";"))))
    if (
        len(directions) != 3
        or {"".join(sorted(s)) for s in directions} != {"FH", "AP", "LR"}
        or values.shape != (3,)
        or not np.isfinite(values).all()
        or not (values > 0).all()
    ):
        raise ValueError(
            "Expected three anatomical encoding axes and matching positive VENC"
        )
    return values


def get_grid(nt, device, times, key, policy):
    meta = times.get(key)
    return Grid.make(nt, device, meta, policy)


def add_info(batch, grid, local, ids=None, low=None, quality=None):
    device = batch["inputs"][0].device
    local = torch.as_tensor(local, device=device, dtype=torch.long)
    if (
        local.ndim != 1
        or len(local.unique()) != len(local)
        or not bool(((local >= 0) & (local < grid.nt)).all())
    ):
        raise ValueError("Bad absolute time indices")
    if grid.period is None and not bool((local[1:] > local[:-1]).all()):
        raise ValueError("Cannot join last and first frame without verified closure")
    if low is not None:
        ids = torch.as_tensor(ids, device=device, dtype=torch.long)
        if not bool((ids[1:] > ids[:-1]).all()) or not bool(
            ((ids >= 0) & (ids < grid.nt)).all()
        ):
            raise ValueError("Bad context grid")
        low = low.to(device) / batch["scale"]
        quality = quality.to(device)
    batch["inputs"] += (Context(grid, local, ids, low, quality),)
    return batch


class Reader:
    """Use the existing paired window marks, rebuilding a mask only to recover full T."""

    def __init__(self, cfg, root, pairs, opts, device, times):
        self.cfg, self.root, self.opts, self.device, self.times = (
            cfg,
            root,
            opts,
            device,
            times,
        )
        self.cases = {c["case_id"]: c for _, c in pairs}
        self.encodings = {}
        self.train_masks = sampler(cfg)
        self.valid_masks = {r: sampler(cfg, r) for r in cfg["data"]["dev_rates"]}
        self.seen = {}

    def window(self, key, path, role):
        record = json.loads(path.with_name(key + ".json").read_text())
        (entry,) = record["windows"]
        if record["id"] != key or record["role"] != role or entry["file"] != path.name:
            raise ValueError("Cache identity mismatch")
        stamp = (path.stat().st_size, path.stat().st_mtime_ns)
        if key not in self.seen:
            if sha256(path) != entry["sha256"]:
                raise ValueError("Corrupt window")
            self.seen[key] = stamp
        if self.seen[key] != stamp:
            raise ValueError("Changed window")
        win = read_window(path, self.device)
        win.update(
            ts=np.array(entry["ts"]),
            xs=np.array(entry["xs"]),
            nt=shape_for(self.cases[key])[1],
        )
        return win

    def batch(self, key, win, idx, epoch, use_cut):
        batch = make_batch(win, idx, use_cut)
        if key not in self.encodings:
            self.encodings[key] = verify_encoding(
                read_params(self.cases[key]["files"]["params.csv"])
            )
        if not np.allclose(self.encodings[key], win["venc"][0].cpu().numpy()):
            raise ValueError("VENC order mismatch")
        if not self.opts.get("D") and not self.opts.get("E"):
            return batch
        ts, xs, nt = win["ts"], win["xs"], win["nt"]
        grid = get_grid(nt, self.device, self.times, key, self.opts["timing"])
        if not self.opts.get("E"):
            return add_info(batch, grid, ts)
        case = self.cases[key]
        source = stats(case)
        z, y = win["full"].shape[-3:-1]
        acq = (
            self.train_masks if epoch is not None else self.valid_masks[int(batch["R"])]
        )
        pattern, info = acq.get(key, epoch or 0, nt, z, y)
        masks = np.broadcast_to(pattern, (nt, z, y))
        if (
            info["seed"] != win["masks"][idx]["seed"]
            or info["method"] != batch["method"]
            or float(info["requested_R_grid"]) != batch["R"]
            or not np.array_equal(masks[ts], win["masks"][idx]["mask"].cpu().numpy())
        ):
            raise ValueError("Local and context sampling instances disagree")
        ids = np.sort(ts) if self.opts.get("local_only") else np.arange(nt)
        zs, ys = crop_slices(z, y, self.opts["reduction"])
        m = masks[ids, zs, ys]
        ident = [
            key,
            source,
            xs.tolist(),
            ids.tolist(),
            self.opts["reduction"],
            "center-adjoint-v1",
        ]
        token = hashlib.sha256(
            json.dumps(ident, sort_keys=True).encode() + m.tobytes()
        ).hexdigest()
        path = GUARD.directory(self.root / "measured_context") / (token + ".pt")
        if self.cfg["profile"] != "full" and path.exists():
            item = torch.load(GUARD.check(path), map_location="cpu", weights_only=True)
            if item["token"] != token:
                raise ValueError("Unexpected context")
            low, quality = item["low"], item["quality"]
        else:
            samples = observed_center(case, ids, xs, (zs, ys), m)
            expected = (batch["inputs"][0][..., zs, ys, :] * batch["scale"]).cpu()
            torch.testing.assert_close(
                samples[:, :, :, np.searchsorted(ids, ts)],
                expected,
                rtol=3e-5,
                atol=2e-6,
            )
            low, quality = central_adjoint(samples, torch.tensor(m), win["coils"].cpu())
            if stats(case) != source:
                raise RuntimeError("Changed input during feature creation")
            if self.cfg["profile"] != "full":
                atomic_save(dict(token=token, low=low, quality=quality), path)
        return add_info(batch, grid, ts, ids, low, quality)

    def train_batches(self, group, seed, epoch, skip, use_cut):
        items = list(group)
        random.Random(seed + epoch).shuffle(items)
        if self.cfg["profile"] == "full":
            start, offset = divmod(skip, self.cfg["data"]["samples_per_case"])
            for c in items[start:]:
                for win in case_windows(self.cfg, c, epoch, offset, self.train_masks):
                    for name in ("coils", "roi", "full", "venc"):
                        win[name] = win[name].unsqueeze(0).to(self.device)
                    yield (
                        c["case_id"],
                        self.batch(c["case_id"], win, 0, epoch - 1, use_cut),
                    )
                offset = 0
        else:
            for key, path in items[skip:]:
                win = self.window(key, path, "train")
                yield key, self.batch(key, win, epoch - 1, epoch - 1, use_cut)
