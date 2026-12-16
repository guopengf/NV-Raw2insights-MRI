"""Temporal-only schedules and measured-slab reconstruction. The readout tiling is fixed."""

import time
import numpy as np
import torch
from model import metrics
from trainer import forward
from observations import central_adjoint, crop_slices, add_info
from network import Grid, TemporalVelocity
from verification import reset, sync, peak


def blocks(nt, width, mode, cyclic=False):
    """Schedule positions and emit indices. Overlap keeps the most central prediction."""
    length = min(width or nt, nt)
    if not 0 < length <= nt or mode not in (
        "tile",
        "legacy",
        "overlap",
        "long",
        "full",
    ):
        raise ValueError("Invalid time schedule")
    if mode == "legacy" or (cyclic and mode == "tile"):
        for start in range(0, nt, length):
            yield (start + np.arange(length)) % nt, np.arange(min(length, nt - start))
        return
    step = max(1, length // 2) if mode == "overlap" else length
    starts = sorted({min(i, nt - length) for i in range(0, nt, step)})
    if mode == "overlap":
        score = np.abs(
            np.arange(nt)[None, :] - np.asarray(starts)[:, None] - (length - 1) / 2
        )
        owner = score.argmin(0)
    else:
        owner = np.minimum(np.arange(nt) // length, len(starts) - 1)
    for n, s in enumerate(starts):
        keep = np.flatnonzero(owner == n) - s
        if len(keep):
            assert min(keep) >= 0 and max(keep) < length
            yield np.arange(s, s + length), keep


class Slab:
    """The only object seen by inference code. No ROI, GT, or unmasked samples."""

    def __init__(self, get, coils, pattern, venc, rate, grid):
        self.get, self.coils, self.mask, self.venc = get, coils, pattern, venc
        self.grid, self.rate = grid, rate
        self.cache = {}

    def samples(self, ids):
        return self.get(ids, slice(None), slice(None))

    def scale(self, y, ids):
        count = self.mask[ids].sum().item() * y.shape[1] * y.shape[2] * y.shape[-1]
        return max(
            1e-8,
            float((y.abs().square().sum(dtype=torch.float64) / max(count, 1)).sqrt()),
        )

    def common_scale(self, ids):
        en, n = 0.0, 0
        for i in range(0, len(ids), 6):
            idx = ids[i : i + 6]
            y = self.samples(idx)
            en += float(y.abs().square().sum(dtype=torch.float64))
            n += self.mask[idx].sum().item() * y.shape[1] * y.shape[2] * y.shape[-1]
        return max(1e-8, (en / max(1, n)) ** 0.5)

    def context(self, ids, factor):
        key = tuple(ids), factor
        if key not in self.cache:
            zs, ys = crop_slices(*self.mask.shape[-2:], factor)
            values = self.get(ids, zs, ys)
            self.cache = {
                key: central_adjoint(values, self.mask[ids, zs, ys], self.coils)
            }
        return self.cache[key]

    def batch(self, net, ids, available, device, scale=None, grid=None):
        y = self.samples(ids)
        s = scale if scale is not None else self.scale(y, ids)
        inputs = (
            (y / s).to(device),
            self.mask[ids][None, None, None, :, :, :, None].to(device),
            self.coils.to(device),
            torch.tensor([float(self.rate)], device=device),
        )
        b = dict(inputs=inputs, venc=self.venc.to(device), scale=s)
        if isinstance(net, TemporalVelocity):
            g = grid or self.grid
            if net.opts.get("E"):
                # In a decimated acquisition even the auxiliary path sees only retained frames.
                ctx = np.sort(ids) if net.opts.get("local_only") else available
                low, quality = self.context(ctx, net.opts["reduction"])
                add_info(b, g, ids, ctx, low, quality)
            else:
                add_info(b, g, ids)
        return b


def from_hybrid(hybrid, coils, pattern, venc, rate, grid):
    """Hybrid [E,T,C,X,Z,Y], sensitivity [C,X,Z,Y]. Mask before any joint operation."""
    mask = torch.tensor(pattern, dtype=torch.float32)

    def get(ids, zs, ys):
        p = mask[ids, zs, ys]
        part = torch.from_numpy(np.ascontiguousarray(hybrid[:, ids, :, :, zs, ys]))
        measured = torch.where(p[None, :, None, None].bool(), part, 0.0)
        return measured.permute(0, 2, 1, 4, 5, 3)[None].contiguous()

    maps = torch.tensor(np.asarray(coils)).permute(0, 2, 3, 1)[None].contiguous()
    return Slab(get, maps, mask, torch.tensor([venc], dtype=torch.float32), rate, grid)


@torch.no_grad()
def reconstruct(net, slab, available, device, mode, width, scale=None, grid=None):
    grid = grid or slab.grid
    if (
        mode == "legacy"
        and isinstance(net, TemporalVelocity)
        and grid.period is None
        and len(available) % width
    ):
        raise ValueError("Use tile for open-grid temporal adapters")
    result = None
    boundary = np.zeros(len(available), bool)
    coverage = np.zeros(len(available), int)
    scales = []
    reset(device)
    sync(device)
    start = time.monotonic()
    for pos, keep in blocks(
        len(available),
        width,
        mode,
        grid.period is not None and len(available) == grid.nt,
    ):
        batch = slab.batch(net, available[pos], available, device, scale, grid)
        scales.append(float(batch["scale"]))
        out = forward(net, batch)[-1].detach().cpu()[0]
        if not torch.isfinite(out).all():
            raise FloatingPointError("Nonfinite reconstruction")
        if result is None:
            result = torch.empty((4, len(available), *out.shape[2:]), dtype=out.dtype)
        result[:, pos[keep]] = out[:, keep] * batch["scale"]
        coverage[pos[keep]] += 1
        boundary[pos[keep]] = np.minimum(keep, len(pos) - 1 - keep) < 2
        del out, batch
    if not (coverage == 1).all():
        raise RuntimeError("Incomplete temporal assembly")
    sync(device)
    seconds = time.monotonic() - start
    return (
        result,
        boundary,
        dict(
            seconds=seconds,
            frames_s=len(available) / seconds,
            peak_gib=peak(device),
            scale_min=min(scales),
            scale_max=max(scales),
            calls=len(scales),
            attention_frames=min(width or len(available), len(available))
            if getattr(net, "flow_gain", None) is not None
            else 0,
        ),
    )


def grid_trials(nt, length):
    if length < 2 or nt < 2 * length:
        raise ValueError("Insufficient frames for matched grids")
    all_ids = np.arange(nt)
    even = all_ids[::2]
    center = (nt // 2) // 2 * 2
    delta = np.arange(length) - length // 2
    center = min(max(center, -2 * delta.min()), nt - 1 - 2 * delta.max())
    return {
        "native": (all_ids, even),
        "decimated": (even, even),
        "near": (center + delta, np.array([center])),
        "spaced": (center + 2 * delta, np.array([center])),
        "wrong_time": (center + 2 * delta, np.array([center])),
    }


def probe_rows(net, slab, target, roi, device, cfg, do_grid):
    """Scores are uncorrected window diagnostics, never official test metrics."""
    rows = []
    frames = np.arange(slab.grid.nt)

    def evaluate(mode, ids, eval_ids, width, s, scheme, tag, grid=None):
        try:
            out, edges, stats = reconstruct(
                net, slab, ids, device, mode, width, s, grid
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append(dict(schedule=tag, normalization=scheme, status="OOM"))
            return
        pos = np.searchsorted(ids, eval_ids)
        assert np.array_equal(ids[pos], eval_ids)

        def score(idx):
            b = dict(
                target=target[:, ids[idx]][None], venc=slab.venc, roi=roi[None].float()
            )
            return metrics(out[:, idx][None], b)

        row = dict(
            schedule=tag,
            normalization=scheme,
            status="ok",
            input_frames=ids.tolist(),
            target_frames=eval_ids.tolist(),
            **stats,
            **score(pos),
            boundary=edges[pos].tolist(),
            per_frame=[score([k]) for k in pos],
        )
        # Compare the *same* frames at the original six-frame seam for every schedule.
        outer = np.minimum(eval_ids % 6, 5 - eval_ids % 6) < 2
        for key, sel in [("tile_edges", outer), ("tile_centers", ~outer)]:
            if sel.any():
                row[key] = score(pos[sel])
        rows.append(row)

    shared = slab.common_scale(frames)
    for scheme in cfg["scales"]:
        for mode, length in cfg["schedules"].items():
            if (
                mode == "legacy"
                and isinstance(net, TemporalVelocity)
                and slab.grid.period is None
                and len(frames) % length
            ):
                continue
            evaluate(
                mode,
                frames,
                frames,
                length,
                shared if scheme == "shared" else None,
                scheme,
                mode,
            )
    if do_grid and len(frames) >= cfg["min_grid_frames"]:
        length = cfg["grid_length"]
        for tag, (ids, common) in grid_trials(len(frames), length).items():
            grid = None
            if tag == "wrong_time":
                grid = Grid(
                    slab.grid.nt,
                    slab.grid.time * 0.5,
                    slab.grid.period * 0.5 if slab.grid.period else None,
                    slab.grid.unit,
                )
            # Only measurements present on both sides set the common scale.
            evaluate(
                "overlap" if tag in ("native", "decimated") else "tile",
                ids,
                common,
                length,
                slab.common_scale(common),
                "common_targets",
                tag,
                grid,
            )
    return rows
