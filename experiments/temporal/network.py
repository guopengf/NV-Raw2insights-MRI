"""Additive feature adapters for the pinned FlowDenoiser, before its spatial tail."""

from dataclasses import dataclass
from functools import partial
import math

import torch
from torch import nn
from velocity_cg import VelocityUnroll
from models.flowmodl import _spatial_conv, to_complex, to_real


@dataclass(frozen=True)
class Grid:
    """One scan in original acquisition order. Times in seconds or scan fractions."""

    nt: int
    time: torch.Tensor
    period: float | None = None
    unit: str = "fraction"

    @classmethod
    def make(cls, nt, device, meta=None, policy="auto"):
        if policy not in {"auto", "physical", "fraction"} or nt < 1:
            raise ValueError("Invalid timing policy or sequence length")
        meta = meta or {}
        physical = "frame_times_ms" in meta and policy != "fraction"
        if policy == "physical" and not physical:
            raise ValueError("Physical timing requires verified frame_times_ms")
        if physical:
            t = torch.as_tensor(meta["frame_times_ms"], dtype=torch.float64)
            if (
                t.shape != (nt,)
                or not torch.isfinite(t).all()
                or not (t[1:] > t[:-1]).all()
            ):
                raise ValueError("Frame centers must be finite and strictly increasing")
            t = (t - t[0]) / 1000
        else:
            t = torch.arange(nt, dtype=torch.float64) / nt
        period = None
        if meta.get("complete_cycle") is True:
            period = float(meta.get("period_ms", 0)) / 1000 if physical else 1.0
            if not math.isfinite(period) or period <= float(t[-1]):
                raise ValueError(
                    "A verified period longer than the center span is required"
                )
        t = t.to(device=device, dtype=torch.float32)
        if not (t[1:] > t[:-1]).all():
            raise ValueError("Degenerate sampling grid")
        return cls(nt, t, period, "s" if physical else "fraction")


@dataclass(frozen=True)
class Context:
    grid: Grid
    local: torch.Tensor  # original frame ids, [L]
    observed: torch.Tensor | None = None  # admitted frame ids, [S]
    low: torch.Tensor | None = None  # measured central adjoint [B,4,S,z,y,X]
    quality: torch.Tensor | None = None  # occupancy and PSF [1,2,S,z,y,1]


def resample(x, size):
    """Periodic linear interpolation at centered FFT coordinates; never mix X or T."""
    for axis, n in zip((-3, -2), size):
        m = x.size(axis)
        if m == n:
            continue
        src = (torch.arange(n, device=x.device) - n // 2) * (m / n) + m // 2
        lo = src.floor().long()
        w = (src - lo).reshape([n] + [1] * (-axis - 1)).to(x.real.dtype)
        a = x.index_select(axis, lo.remainder(m))
        b = x.index_select(axis, (lo + 1).remainder(m))
        x = a + (b - a) * w
    return x


def bin_width(t, period):
    if t.numel() == 1:
        return torch.ones_like(t)
    gaps = t[1:] - t[:-1]
    if period is None:
        return torch.cat([gaps[:1], (gaps[1:] + gaps[:-1]) / 2, gaps[-1:]])
    last = (period - t[-1] + t[0]).reshape(1)
    all_gaps = torch.cat([gaps, last])
    return 0.5 * (all_gaps + all_gaps.roll(1))


class TimeKernel(nn.Module):
    """Signed depthwise weights. No spatial coordinates are passed to the MLP."""

    def __init__(self, mode, c, hidden, limit, coord_stats=None):
        super().__init__()
        self.mode, self.limit = mode, limit
        if mode == "table":
            self.table = nn.Embedding(2 * limit + 1, c)
            nn.init.normal_(self.table.weight, std=0.13)
        elif mode in {"inr", "index", "index_T", "inr_T_std", "index_T_std"}:
            if mode in {"index_T_std", "inr_T_std"}:
                if coord_stats is None:
                    raise ValueError("Standardized kernels require frozen Train statistics")
                mean = torch.tensor(coord_stats["mean"], dtype=torch.float32)
                std = torch.tensor(coord_stats["std"], dtype=torch.float32)
                if (mean.shape != (2,) or std.shape != (2,)
                        or not torch.isfinite(mean).all() or not torch.isfinite(std).all()
                        or not (std > 0).all()):
                    raise ValueError("Invalid coordinate statistics")
                self.register_buffer("mean", mean)
                self.register_buffer("std", std)
            self.mlp = nn.Sequential(
                nn.Linear(2, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, c),
            )
        else:
            raise ValueError(mode)

    def forward(self, grid, ids, query, radius=None, confidence=None, difference=True):
        # IDs are a subset of the original acquisition, never renumbered for INR.
        t = grid.time[ids]
        dt = t[None, :] - t[query, None]
        pos = torch.arange(len(ids), device=t.device)
        lag = pos[None, :] - query[:, None]
        if grid.period is not None:
            period = grid.period
            dt = (dt + period / 2).remainder(period) - period / 2
            # Use ordinal wrap only for an admitted whole-cycle sequence.
            if len(ids) == grid.nt:
                lag = (lag + len(ids) // 2).remainder(len(ids)) - len(ids) // 2
            angle = dt * (2 * math.pi / period)
            coords = torch.stack((angle.sin(), 1 - angle.cos()), -1) * (
                period / (2 * math.pi)
            )
        else:
            coords = torch.stack((dt, torch.zeros_like(dt)), -1)
        if self.mode == "table":
            if len(ids) > self.limit + 1 and radius is None:
                raise ValueError("Increase max_frames for the global discrete table")
            weights = self.table(lag.clamp(-self.limit, self.limit) + self.limit)
        else:
            if self.mode in {"index_T_std", "inr_T_std"}:
                if grid.unit != "fraction" or grid.period is not None:
                    raise ValueError("Use the same open fractional frame grid as in training")
                offset = 20 * dt if self.mode == "inr_T_std" else lag.float() / 20
                cond = torch.full_like(offset, math.log(grid.nt / 20))
                coords = (torch.stack((offset, cond), -1) - self.mean) / self.std
            elif self.mode != "inr":
                offset = lag.float() / 20
                cond = torch.full_like(
                    offset, math.log(grid.nt / 20) if self.mode == "index_T" else 0
                )
                coords = torch.stack((offset, cond), -1)
            weights = self.mlp(coords)
        # One acquisition per batch. The quadrature normalizer is positive, the learned kernel is signed.
        # A verified circular tile can straddle the origin. Integrate on its
        # unwrapped support, without assigning missing phases to the end bins.
        timeline = t
        if grid.period is not None:
            timeline = t + (t < t[:1]).to(t.dtype) * grid.period
        widths = bin_width(timeline, grid.period if len(ids) == grid.nt else None)
        a = widths[None, :].expand_as(dt)
        if radius is not None:
            a = a * (lag.abs() <= radius)
        if difference:
            a = a * (lag != 0)
        if confidence is not None:
            a = a * confidence[None, :]
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-12)
        w = (weights.float() * a.unsqueeze(-1)).permute(2, 0, 1)
        if difference:
            w = w - w.sum(-1, keepdim=True) * (pos[None, :] == query[:, None])[None]
        return w


def mix(w, h):
    # [C,Q,T] @ [B,C,T,N] -> [B,C,Q,N]. No B,C,Q,T,Z,Y,X copies.
    out = torch.matmul(w.to(h.dtype), h.flatten(3))
    return out.unflatten(-1, h.shape[3:])


def point(layer, h):
    return layer(h.movedim(1, -1)).movedim(-1, 1)


def zero_projection(c):
    layer = nn.Linear(c, 64, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


class CycleEncoder(nn.Module):
    """Confidence-weighted anatomy + signed changes, learned at low Z/Y resolution."""

    def __init__(self, c):
        super().__init__()
        self.space = nn.Sequential(
            nn.Conv3d(15, c, 1),
            nn.SiLU(),
            nn.Conv3d(c, c, 3, padding=1, groups=c),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(nn.Linear(3 * c, c), nn.SiLU())

    def forward(self, ctx, kernel, query):
        z, quality = ctx.low, ctx.quality
        a = z.abs()
        # Using within-frame power prevents unrelated frames from modifying q.
        noise = 0.05**2 * a.square().mean((1, 3, 4, 5), keepdim=True).clamp_min(1e-12)
        power = a.square()
        rel = power / (power + noise)
        pair = (rel[:, 1:] * rel[:, :1]).sqrt()
        unit = z / a.clamp_min(1e-12)
        q = pair * unit[:, 1:] * unit[:, :1].conj()
        inp = torch.cat(
            (
                torch.log1p(a),
                q.real,
                q.imag,
                pair,
                quality.expand(-1, -1, -1, -1, -1, z.size(-1)),
            ),
            1,
        )
        b, _, s, nz, ny, x = inp.shape
        feat = self.space(inp.transpose(1, 2).reshape(b * s, 15, nz, ny, x))
        feat = feat.reshape(b, s, -1, nz, ny, x).transpose(1, 2)
        confidence = quality[0, 0, :, 0, 0, 0]
        feat = feat * (confidence > 0).to(feat.dtype).view(1, 1, -1, 1, 1, 1)
        w = kernel(ctx.grid, ctx.observed, query, confidence=confidence)
        tw = (
            bin_width(
                ctx.grid.time[ctx.observed],
                ctx.grid.period if s == ctx.grid.nt else None,
            )
            * confidence
        )
        avg = (feat * (tw / tw.sum().clamp_min(1e-12)).view(1, 1, -1, 1, 1, 1)).sum(
            2, keepdim=True
        )
        current = feat.index_select(2, query)
        combined = torch.cat((current, avg.expand_as(current), mix(w, feat)), 1)
        return point(self.fuse, combined) * (confidence.sum() > 0)


class TemporalVelocity(VelocityUnroll):
    """Unmodified B8F solve. Only the 64-channel input to the final Conv3d changes."""

    def __init__(self, model_cfg, opts):
        super().__init__("B8F", model_cfg)
        self.opts = opts
        self.stages = tuple(i - 1 for i in opts["stages"])
        if (
            not self.stages
            or len(set(self.stages)) != len(self.stages)
            or not set(self.stages) <= set(range(8))
        ):
            raise ValueError("stages are distinct one-based cascade ids")
        c = opts["channels"]
        if min(opts["radius"], c, opts["reduction"], opts["max_frames"] - 1) < 1:
            raise ValueError("Check support, width, reduction and max_frames")
        self.kernels = nn.ModuleDict()
        for branch in ("D", "E"):
            if kind := opts.get(branch):
                label = kind if kind != "table" else "table_" + branch
                if label not in self.kernels:
                    limit = opts["radius"] if branch == "D" else opts["max_frames"] - 1
                    self.kernels[label] = TimeKernel(
                        kind, c, opts["hidden"], limit, opts.get("coord_stats")
                    )
        if opts.get("D"):
            self.down = nn.ModuleDict(
                {str(i): nn.Linear(64, c, bias=False) for i in self.stages}
            )
            self.up = nn.ModuleDict({str(i): zero_projection(c) for i in self.stages})
        if opts.get("E"):
            self.cycle = CycleEncoder(c)
            self.condition = nn.ModuleDict(
                {str(i): zero_projection(c) for i in self.stages}
            )

    def kernel(self, which):
        mode = self.opts[which]
        return self.kernels[mode if mode != "table" else "table_" + which]

    def prior(self, weights, cycle, k, den, x, rate):
        if k not in self.stages:
            return den(x, usrate=rate)
        # Mirror the pinned FlowDenoiser's short orchestration. No forward hooks,
        # state mutation or renamed parameters during checkpoint recomputation.
        r = to_real(x)
        with torch.autocast(
            device_type=r.device.type, dtype=torch.bfloat16, enabled=den.use_amp
        ):
            h = _spatial_conv(den.head, r)
            g, b = den._film_params(rate, None, h.size(0), h.device, h.dtype)
            h = h * (1 + g) + b
            for block in den.blocks:
                h = block(h) * (1 + g) + b
            if weights is not None:
                h = h + point(
                    self.up[str(k)], mix(weights, point(self.down[str(k)], h))
                )
            if cycle is not None:
                h = h + resample(point(self.condition[str(k)], cycle), h.shape[3:5])
            correction = _spatial_conv(den.tail, h)
        return to_complex(r + correction.float())

    def forward(self, y, mask, coils, rate, context, venc):
        if y.shape[0] != 1 or context.local.shape != (y.shape[3],):
            raise ValueError(
                "Exactly one scan with one frame id per time step required"
            )
        ids = context.local
        w = cycle = None
        if self.opts.get("D"):
            w = self.kernel("D")(
                context.grid,
                ids,
                torch.arange(len(ids), device=y.device),
                radius=self.opts["radius"],
                difference=self.opts["difference"],
            )
        if self.opts.get("E"):
            if (
                context.low is None
                or context.low.shape[2] != len(context.observed)
                or context.low.shape[-1] != y.shape[-1]
            ):
                raise ValueError("Unaligned context")
            match = ids[:, None] == context.observed[None, :]
            if not bool((match.sum(1) == 1).all()):
                raise ValueError("A target is absent or duplicated in context")
            cycle = self.cycle(context, self.kernel("E"), match.long().argmax(1))
        return self._unroll(y, mask, coils, rate, venc, partial(self.prior, w, cycle))
