"""Conditional OFM-TVS for relative MRI phases, adapted from Luo et al., CVPR 2026.

Algorithm time s is unrelated to the acquired cardiac frame index. All phase
states are in radians in one chart relative to the incoming complex prior.
There is no image displacement model or estimate of physical acceleration.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def pair(x):
    return x[:, 1:] * x[:, :1].conj()


def lift(z, delta):
    """Minimum amplitude-weighted rotation with prescribed relative phases."""
    theta = torch.cat((torch.zeros_like(delta[:, :1]), delta), dim=1)
    weight = z.abs().square()
    theta = theta - (theta * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1e-12)
    return z * torch.complex(theta.cos(), theta.sin())


def frames(x):
    # [B,C,T,Z,Y,X] -> [BT,C,Z,Y,X], without flattening velocity encodings into T
    return x.transpose(1, 2).flatten(0, 1).contiguous()


def unstack(x, batch):
    return x.unflatten(0, (batch, -1)).transpose(1, 2)


def resize(x, size):
    return F.interpolate(x, size=size, mode="trilinear", align_corners=False)


class SpaceTimeBlock(nn.Module):
    """Spatial 3-D residual with a non-periodic cardiac-time convolution."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.temporal = nn.Conv1d(channels, channels, 3, padding=1)
        self.mix = nn.Conv3d(channels, channels, 1)

    def forward(self, x, batch):
        h = self.body(x)
        n, c, z, y, w = h.shape
        series = unstack(h, batch).permute(0, 3, 4, 5, 1, 2).reshape(-1, c, n // batch)
        t = self.temporal(series).reshape(batch, z, y, w, c, n // batch)
        t = t.permute(0, 5, 4, 1, 2, 3).reshape_as(h)
        return x + self.mix(h + F.silu(t))


class TemporalMatching(nn.Module):
    """Match phase-context tokens across the acquired time window at each coarse location."""

    def __init__(self, channels):
        super().__init__()
        self.qkv = nn.Conv3d(channels, 3 * channels, 1)
        self.project = nn.Conv3d(channels, channels, 1)

    def forward(self, h, batch):
        n, c, z, y, x = h.shape
        tokens = unstack(self.qkv(h), batch).permute(0, 3, 4, 5, 2, 1)
        q, k, v = tokens.reshape(-1, 1, n // batch, 3 * c).chunk(3, -1)
        weights = ((q @ k.transpose(-1, -2)) / math.sqrt(c)).softmax(-1)
        result = (weights @ v).reshape(batch, z, y, x, n // batch, c)
        return h + self.project(result.permute(0, 4, 5, 1, 2, 3).reshape_as(h))


class TransportCell(nn.Module):
    """Shared time-conditioned recurrent field. The initial state is inferred once per window."""

    def __init__(self, width):
        super().__init__()
        c = 2 * width
        self.register_buffer("frequencies", math.pi * 2 ** torch.arange(8, dtype=torch.float32))
        self.embed = nn.Sequential(nn.Linear(16, c), nn.SiLU(), nn.Linear(c, 2 * c))
        self.state = nn.Sequential(
            nn.Conv3d(15, width, 3, stride=(2, 2, 1), padding=1),
            nn.SiLU(),
            nn.Conv3d(width, c, 3, stride=(2, 2, 1), padding=1),
        )
        self.fuse = nn.Conv3d(c * 2, c, 1)
        self.gates = nn.Conv3d(c * 2, c * 2, 3, padding=1)
        self.update = nn.Conv3d(c * 2, c, 3, padding=1)
        self.process = SpaceTimeBlock(c)
        self.decode = nn.Conv3d(c + width, width, 3, padding=1)
        self.refine = SpaceTimeBlock(width)
        self.out = nn.Conv3d(width, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, xt, s, low, high, hidden, cost):
        b = xt.shape[0]
        # Correlate the current candidate phasors with the adjoint at the same voxel.
        # A shift in image coordinates is not a velocity label in phase-contrast MRI.
        co, si = xt.cos(), xt.sin()
        re, im = cost.chunk(2, 1)
        st = self.state(frames(torch.cat([xt / math.pi, co, si, re * co + im * si, im * co - re * si], 1)))
        t = s.reshape(b, 1) * self.frequencies
        film = self.embed(torch.cat((t.cos(), t.sin()), -1)).repeat_interleave(xt.size(2), 0)
        scale, bias = film[:, :, None, None, None].chunk(2, 1)
        inp = self.fuse(torch.cat((low, st), 1)) * (1 + scale) + bias
        reset, gate = self.gates(torch.cat([inp, hidden], 1)).sigmoid().chunk(2, 1)
        candidate = self.update(torch.cat([inp, reset * hidden], 1)).tanh()
        hidden = torch.lerp(hidden, candidate, gate)
        h = resize(self.process(hidden, b), high.shape[-3:])
        h = self.decode(torch.cat([h, high], 1))
        delta = resize(self.out(self.refine(h, b)), xt.shape[-3:])
        return unstack(delta, b), hidden


@dataclass
class Path:
    coarse: torch.Tensor
    x0: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor
    cost: torch.Tensor
    confidence: torch.Tensor
    prior: torch.Tensor


def euler(field, state, x0, step_count):
    """Algorithm 2, Eq. 9. Keep x0-xi constant throughout integration (xi=0)."""
    if not isinstance(step_count, int) or step_count < 1:
        raise ValueError("positive integer number of integration steps required")
    xt = x0
    for j in range(1, step_count + 1):
        s = x0.new_full((x0.size(0),), j / step_count)
        proxy, state = field(xt, s, state)
        xt = xt + (proxy - x0) / step_count
    return xt


class PhaseMatching(nn.Module):
    """Predict a learned transport prior, sample it and integrate TVS in a fixed chart."""

    def __init__(self, width=40, steps=4, sigma=0.05, recompute=True):
        super().__init__()
        if (
            width < 8
            or width % 8
            or not isinstance(steps, int)
            or steps < 1
            or not math.isfinite(sigma)
            or sigma < 0
        ):
            raise ValueError("Invalid FM width, step count or initial standard deviation")
        self.steps, self.sigma, self.recompute = steps, sigma, recompute
        self.stem = nn.Conv3d(23, width, 3, stride=(2, 2, 1), padding=1)
        self.hi = SpaceTimeBlock(width)
        self.down = nn.Conv3d(width, 2 * width, 3, stride=(2, 2, 1), padding=1)
        self.lo = SpaceTimeBlock(2 * width)
        self.match = TemporalMatching(2 * width)
        self.coarse = nn.Conv3d(2 * width, 3, 3, padding=1)
        nn.init.zeros_(self.coarse.weight)
        nn.init.zeros_(self.coarse.bias)
        self.cell = TransportCell(width)

    def _call(self, fn, *args):
        if self.recompute and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        return fn(*args)

    def _encode(self, features):
        b = features.size(0)
        high = self.hi(self.stem(frames(features)), b)
        low = self.match(self.lo(self.down(high), b), b)
        coarse = unstack(resize(self.coarse(low), features.shape[-3:]), b)
        return high, low, math.pi * coarse.tanh()

    def prepare(self, z, adjoint, residual, rate, venc, noise):
        """All inputs are observable. Residual is A^H(y-Az) with the actual mask."""
        if (
            z.ndim != 6
            or z.size(1) != 4
            or not z.is_complex()
            or adjoint.shape != z.shape
            or residual.shape != z.shape
        ):
            raise ValueError("Expected matching complex [B,4,T,Z,Y,X] images")
        if noise.shape != z[:, 1:].shape or noise.is_complex():
            raise ValueError("Expected real phase noise [B,3,T,Z,Y,X]")
        b = len(z)
        a = z.abs()
        rms2 = a.square().mean((1, 2, 3, 4, 5), keepdim=True).clamp_min(1e-12)
        amp = a.amin(1, keepdim=True).square()
        confidence = (amp / (amp + 0.05**2 * rms2)).detach()
        unit = z / a.clamp_min(1e-5 * rms2.sqrt())
        rel = pair(unit)
        observed = pair(adjoint / adjoint.abs().clamp_min(1e-5 * rms2.sqrt()))
        corr = observed * rel.conj()
        cost = torch.cat([corr.real, corr.imag], 1)
        err = residual * unit.conj() / rms2.sqrt()
        metadata = torch.cat([(rate.reshape(b, 1) / 30).log(), (venc / 100).log()], 1)
        metadata = metadata.view(b, 4, 1, 1, 1, 1).expand_as(a)
        features = torch.cat(
            [torch.log1p(a / rms2.sqrt()), rel.real, rel.imag, err.real, err.imag, metadata, confidence], 1
        )
        high, low, coarse = self._call(self._encode, features)
        x0 = coarse + self.sigma * noise
        return Path(coarse, x0, low, high, cost, confidence, z)

    def _field(self, path, xt, s, hidden):
        update, h = self._call(self.cell, xt, s, path.low, path.high, hidden, path.cost)
        return path.coarse + update, h

    def forward(self, z, adjoint, residual, rate, venc, *, noise):
        path = self.prepare(z, adjoint, residual, rate, venc, noise)

        def field(xt, s, h):
            return self._field(path, xt, s, h)

        end = euler(field, path.low.tanh(), path.x0, self.steps)
        return lift(z, path.confidence * end), path

    def matching_loss(self, path, target, s):
        """Algorithm 1. No reference-derived tensor enters the rollout or the final CG."""
        if (
            target.shape != path.prior.shape
            or s.shape != (len(target),)
            or not torch.all((s >= 0) & (s <= 1))
        ):
            raise ValueError("Expected one bridge time in [0,1] per example")
        with torch.no_grad():
            # One principal residual chart. No interpolation of wrapped absolute angles.
            d = torch.angle(pair(target) * pair(path.prior).conj())
            t = s.view(-1, 1, 1, 1, 1, 1)
            xt = torch.lerp(path.x0.detach(), d, t)
            power = target.abs().amin(1, keepdim=True).square()
            floor = 0.05**2 * target.abs().square().mean((1, 2, 3, 4, 5), keepdim=True)
            w = power / (power + floor).clamp_min(1e-12)
        proxy, _ = self._field(path, xt, s, path.low.tanh())
        # Both terms supervise displacement from xi. The coarse term learns the initial mean.
        err = (proxy - d).square() + 0.25 * (path.coarse - d).square()
        return (err * w).sum() / (3 * w.sum()).clamp_min(1e-12)
