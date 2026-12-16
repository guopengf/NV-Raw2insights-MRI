"""Train-only, versioned window cache for the short paired ablation."""

import hashlib
import json
import uuid
from pathlib import Path

import h5py
import numpy as np
import torch
from model import make_sense_ops

from experiments.paper.common.data import CaseFrames, as_complex
from experiments.paper.common.manifest import read_params
from experiments.paper.common.online_sampling import OnlineUndersampling
from experiments.paper.common.safety import OutputGuard, sha256

INPUTS = ("kdata_full.mat", "coilmap.mat", "params.csv", "segmask.mat")
GUARD = OutputGuard((Path("/media"), Path("/mnt/nas")))


def atomic_save(value, path):
    path = GUARD.check(path)
    tmp = GUARD.check(path.with_suffix(f".{uuid.uuid4().hex}.part"))
    torch.save(value, tmp)
    tmp.replace(path)


def shape_for(case):
    return json.loads(
        next(
            r["shape"]
            for r in case["rows"]
            if r["target_file"].endswith("/kdata_full.mat")
        )
    )


def sampler(cfg, rate=None):
    spec = cfg["online_undersampling"].copy()
    if rate is not None:
        spec.update(
            methods=[cfg["data"]["dev_method"]],
            rate_mode="integer",
            rate_range=[rate, rate],
        )
    return OnlineUndersampling(spec, seed=cfg["seed"])


def estimate(cfg, cases):
    d = cfg["data"]
    nbytes = 0
    for role, case in cases:
        e, nt, c, z, y, nx = shape_for(case)
        if nt < d["frames"] or nx < d["x_slices"] or e != 4:
            raise ValueError(f"Invalid planned window for {case['case_id']}")
        nbytes += (
            d[role + "_windows"] * (e * d["frames"] + 1) * c * z * y * d["x_slices"] * 8
        )
    return nbytes


def stats(case):
    values = {}
    for key in INPUTS:
        path = Path(case["files"][key])
        s = path.stat()
        expected = int(
            next(
                r["size_bytes"]
                for r in case["rows"]
                if r["target_file"].endswith("/" + key)
            )
        )
        values[key] = {
            "bytes": s.st_size,
            "mtime_ns": s.st_mtime_ns,
            "manifest_bytes": expected,
        }
    return values


def plan_windows(case_id, shape, roi, cfg, role):
    d = cfg["data"]
    _, nt, _, _, _, nx = shape
    size, length = d["x_slices"], d["frames"]
    rng = np.random.default_rng(
        int(hashlib.sha256(f"{case_id}/{cfg['seed']}".encode()).hexdigest()[:16], 16)
    )
    count = d[role + "_windows"]
    density = roi.sum((0, 1)).astype(float)
    if density.sum() == 0:
        raise ValueError(f"No vascular ROI in {case_id}")
    start = int(rng.integers(nt))
    plans = []
    for j in range(count):
        # ROI is used for crop selection and scoring, never as a model input.
        mid = int(rng.choice(nx, p=density / density.sum()))
        xs = np.arange(size) + np.clip(mid - size // 2, 0, nx - size)
        ts = (np.arange(length) + start + j * nt // count) % nt
        if d.get("open_time", False):
            ts = np.arange(length) + (start + j * nt // count) % (nt - length + 1)
        plans.append((xs, ts, None, None))
    return plans


def build_case(cfg, case, role, folder, sample, validation):
    cid = case["case_id"]
    assert case["dataset_group"] == "train"
    paths = case["files"]
    before = stats(case)
    changed = [
        key for key, item in before.items() if item["bytes"] != item["manifest_bytes"]
    ]
    if changed:
        print(
            f"  {cid}: current NAS size differs from historical manifest for {changed}",
            flush=True,
        )
    with h5py.File(paths["segmask.mat"], "r") as f:
        roi = f["segmask"][...] > 0.5
    with h5py.File(paths["coilmap.mat"], "r") as f:
        coils = as_complex(f["coilmap"][...])
    params = read_params(paths["params.csv"])
    venc = torch.tensor(
        [float(v) for v in params["VENC"].split(";")], dtype=torch.float32
    )
    if venc.numel() != 3 or not torch.isfinite(venc).all() or not (venc > 0).all():
        raise ValueError(f"Invalid VENC for {cid}")
    items = []
    with h5py.File(paths["kdata_full.mat"], "r", rdcc_nbytes=64 * 1024**2) as f:
        raw = f["kdata_full"]
        e, nt, c, z, y, nx = raw.shape
        if (
            list(raw.shape) != shape_for(case)
            or coils.shape != (c, z, y, nx)
            or roi.shape != (z, y, nx)
            or e != 4
        ):
            raise ValueError(f"Shape mismatch in {cid}")
        plans = plan_windows(cid, raw.shape, roi, cfg, role)
        reader = CaseFrames(raw, plans, 512 * 1024**2)
        for i, (xs, ts, _, _) in enumerate(plans):

            def sliced(pair):
                pattern, info = pair
                chosen = (
                    np.broadcast_to(pattern, (len(ts), z, y))
                    if pattern.ndim == 2
                    else pattern[ts]
                )
                return {
                    "mask": torch.from_numpy(chosen.astype(np.uint8)),
                    "R": float(info["requested_R_grid"]),
                    "seed": int(info["seed"]),
                    "method": info["method"],
                }

            if role == "train":
                masks = [
                    sliced(sample.get(cid, epoch, nt, z, y))
                    for epoch in range(cfg["training"]["epochs"])
                ]
            else:
                masks = [sliced(s.get(cid, 0, nt, z, y)) for s in validation]
            maps = torch.from_numpy(np.take(coils, xs, axis=-1))
            maps = maps / torch.linalg.vector_norm(maps, dim=0, keepdim=True).clamp_min(
                1e-8
            )
            slab = (
                torch.from_numpy(reader.read(i, ts, xs))
                .permute(0, 2, 1, 4, 5, 3)
                .contiguous()
            )
            if not torch.isfinite(slab).all() or not torch.isfinite(maps).all():
                raise ValueError(f"Nonfinite k-space or coils for {cid}")
            name = f"{cid}_w{i}.pt"
            record = {
                "full": slab,
                "coils": maps,
                "roi": torch.from_numpy(np.take(roi, xs, axis=-1)),
                "venc": venc,
                "masks": masks,
            }
            atomic_save(record, folder / name)
            items.append(
                {
                    "file": name,
                    "sha256": sha256(folder / name),
                    "xs": xs.tolist(),
                    "ts": ts.tolist(),
                    "masks": [
                        {
                            "R": m["R"],
                            "seed": m["seed"],
                            "method": m["method"],
                            "sha256": hashlib.sha256(
                                m["mask"].numpy().tobytes()
                            ).hexdigest(),
                        }
                        for m in masks
                    ],
                }
            )
            del slab, record
    if before != stats(case):
        raise RuntimeError(
            f"File changed while reading {cid}. Retry after copying is complete."
        )
    return {
        "id": cid,
        "role": role,
        "inputs": before,
        "venc_order": params["venc_order"],
        "spatial_order": params["spatial_order"],
        "venc": venc.tolist(),
        "windows": items,
    }


def read_window(path, device):
    win = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("full", "coils", "roi", "venc"):
        win[k] = win[k].unsqueeze(0).to(device=device)
    return win


def make_batch(win, idx, use_cut=False):
    m = win["masks"][idx]
    full, coils = win["full"], win["coils"]
    # [B,E,C,T,Z,Y,X], mask shared across E,C,X and normalisation shared across E,T.
    mask = m["mask"].to(device=full.device, dtype=torch.float32)[
        None, None, None, :, :, :, None
    ]
    measured = full * mask
    count = mask.sum() * full.shape[1] * full.shape[2] * full.shape[-1]
    scale = (measured.abs().square().sum() / count.clamp_min(1)).sqrt().clamp_min(1e-8)
    _, fh = make_sense_ops(coils, decouple_readout=True)
    target = fh(full) / scale
    rate = torch.tensor([m["R"]], device=full.device, dtype=torch.float32)
    batch = dict(
        inputs=(measured / scale, mask, coils, rate),
        scale=scale,
        target=target,
        mask=mask,
        coils=coils,
        roi=win["roi"].float(),
        venc=win["venc"],
        R=m["R"],
        method=m["method"],
    )
    if use_cut:
        batch["full"] = full / scale
    return batch
