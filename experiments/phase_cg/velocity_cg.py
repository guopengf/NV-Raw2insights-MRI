"""VENC-aware, four-encoding data consistency on [B,4,T,Z,Y,X] complex images.

Only acquisition data and metadata enter the forward path. No segmentation or target.
The signed correction, gate, and the real-linear metric stay fixed within each CG.
"""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from model import JointUnroll, conjugate_gradient, coordinates, make_sense_ops, phase_energy, project


def relative_venc(venc, ref):
    """Physical component order follows encodings 1:4, not spatial axes."""
    if venc.shape != (ref.shape[0], 3):
        raise ValueError("Expected positive VENC in encoding order [batch,3]")
    v = venc.to(device=ref.device, dtype=ref.real.dtype)
    if not bool((torch.isfinite(v) & (v > 0)).all()):
        raise ValueError("VENC must be finite and positive")
    return (v / v.amax(1, keepdim=True)).view(-1, 3, 1, 1, 1, 1)


def velocity_rows(frame, v):
    """Sparse rows of sqrt(3/trace(J*J)) J after the unit phase rotation.

    J_j h = VENC_j/pi * (Im(conj(u_j) h_j)/a_j - Im(conj(u_0) h_0)/a_0).
    Common factors cancel. Premultiplying by the weakest amplitude avoids 1/0.
    Disable the correction when any amplitude is below the numerical floor.
    """
    _, a, _, _, rms2 = frame
    floor = rms2.sqrt() * 1e-6
    weak = a.amin(1, keepdim=True)
    inv = torch.where(weak > floor, weak, 0.0) / a.clamp_min(floor)
    ref, enc = v * inv[:, :1], v * inv[:, 1:]
    trace = (ref.square() + enc.square()).sum(1, keepdim=True)
    scale = math.sqrt(3.0) * torch.rsqrt(trace.clamp_min(1e-12))
    return ref * scale, enc * scale


def velocity_metric(unit, rows, h):
    """Matrix-free K h in the real inner product. K is PSD, K z = 0, trace <= 3."""
    ref, enc = rows
    tangent = (unit.conj() * h).imag
    dv = enc * tangent[:, 1:] - ref * tangent[:, :1]
    back = torch.cat((-(ref * dv).sum(1, keepdim=True), enc * dv), dim=1)
    return 1j * unit * back


@torch.no_grad()
def flow_attention(frame, v):
    """Window-wide, PC-MRA-style saliency. No label, phase unwrap or extra head.

    Use the RMS of the three local velocity components across observed phases.
    It preserves steady flow and does not cancel flow reversal. The score is
    recomputed from every denoised prior. Its scale cancels within each sample.
    Stop gradients on this path so the optimizer cannot improve the attention
    score by moving the phase estimates. The signed gains still receive gradients.
    """
    unit, a, _, _, rms2 = frame
    q = unit[:, 1:] * unit[:, :1].conj()
    valid = a.amin(1, keepdim=True) > rms2.sqrt() * 1e-6
    phase = torch.where(valid, torch.angle(q), 0.0)
    speed2 = (v * phase).square().sum(1, keepdim=True)
    contrast = speed2.mean(2, keepdim=True).sqrt()
    strength = a[:, :1].mean(2, keepdim=True) * contrast / rms2.sqrt()
    mean = strength.mean((3, 4, 5), keepdim=True)
    return strength / (strength + mean + 1e-6)


def center_attention(score, gate):
    """Redistribute modulation without shifting its gated mean before clipping."""
    dims = (2, 3, 4, 5)
    mean = (score * gate).sum(dims, keepdim=True) / gate.sum(dims, keepdim=True).clamp_min(1e-12)
    return score - mean


def correction(frame, v, rho, gain=None, attention_mode="aligned"):
    """Return a dimensionless multiplier for K. The eigenvalues of I+dK lie in [1/4,4]."""
    weak = frame[1].amin(1, keepdim=True)
    gate = torch.where(weak > frame[4].sqrt() * 1e-6, frame[3], 0.0)
    change = rho - 1.0
    if attention_mode not in ("aligned", "off", "shifted"):
        raise ValueError("Unsupported attention intervention")
    if gain is not None and attention_mode != "off":
        score = flow_attention(frame, v)
        if attention_mode == "shifted":
            # Translate within the two phase-encode axes, keeping the score histogram.
            score = score.roll((score.size(-3) // 2, score.size(-2) // 2), dims=(-3, -2))
        change = change + 0.25 * torch.tanh(4 * gain) * center_attention(score, gate)
    # K has trace three, unlike the idempotent phase projection. The B5 bound
    # on rho alone would no longer be sufficient for positive definiteness.
    return change.clamp(-0.25, 1.0) * gate


def solve_dc(mode, z, ahy, normal, at_z, lam, frame, v, rho, gain, steps, attention_mode="aligned"):
    """B7 matches B8's mean change across eight real coordinates (same inputs)."""

    def ata(h):
        return at_z if h is z else normal(h)

    if mode == "B2g":
        # Reference experiment: fixed rho=0.9 with the original phase projector.
        delta = -0.1 * lam * frame[3]

        def lhs(h):
            return ata(h) + lam * h + delta * project(frame, h)
    else:
        delta = lam * correction(frame, v, rho, gain, attention_mode)
        if mode == "B7":
            w = lam + (3 / 8) * delta
            # In contrast to K, the identity does not annihilate z.
            return conjugate_gradient(lambda h: ata(h) + w * h, ahy + w * z, z, steps)
        if mode not in ("B8", "B8F"):
            raise ValueError(mode)
        rows = velocity_rows(frame, v)

        def lhs(h):
            return ata(h) + lam * h + delta * velocity_metric(frame[0], rows, h)

    return conjugate_gradient(lhs, ahy + lam * z, z, steps)


def encoding_weight(h, differential):
    """P + differential * (I-P), where P projects onto the shared encoding."""
    if not math.isfinite(differential) or differential <= 0:
        raise ValueError("A positive finite differential weight is required")
    if differential == 1:
        return h
    common = h.mean(1, keepdim=True)
    return common + differential * (h - common)


class VelocityUnroll(JointUnroll):
    """B2g/B7 controls, B8 velocity metric and B8F with flow attention. A off, C on."""

    def __init__(self, mode, config):
        if mode not in ("B2g", "B7", "B8", "B8F"):
            raise ValueError(f"Unknown variant {mode}")
        super().__init__((False, mode != "B2g", True), config)
        self.mode = mode
        self.attention_mode = "aligned"
        self.flow_gain = nn.Parameter(torch.zeros(len(self.base.cascades))) if mode == "B8F" else None

    def stage(self, k, x, ahy, mask, coils, rate, v, prior=None):
        den = self.base.cascades[k].denoiser
        z = den(x, usrate=rate) if prior is None else prior(k, den, x, rate)
        return self.solve_prior(k, z, ahy, mask, coils, rate, v)

    def solve_prior(self, k, z, ahy, mask, coils, rate, v, *, differential=1.0, anchor=None, lambda_floor=0.0):
        """Freeze the velocity metric only after any learned prior correction."""
        f, fh = make_sense_ops(coils, decouple_readout=True)

        def normal(h):
            return fh(mask * f(h))

        stage = self.base.cascades[k]
        lam = stage._effective_lam(rate, z) if anchor is None else anchor(rate)
        if lambda_floor > 0:
            lam = lam.clamp_min(lambda_floor)
        frame = coordinates(z)
        at_z = normal(z)
        rho = None
        if self.logit is not None:
            # Keep B5's residual statistic identical to isolate the change in geometry.
            s = phase_energy(frame, ahy - at_z, ahy)
            b, c, d = self.logit[k]
            r = rate.reshape(-1, 1, 1, 1, 1, 1)
            rho = torch.exp(math.log(4) * torch.tanh(b + c * torch.log(r / 30) + d * (2 * s - 1)))
        gain = None if self.flow_gain is None else self.flow_gain[k]
        if differential != 1.0:
            # Shared sampling and coil maps make the encoding projection commute
            # with A. Weight both sides, including the cached product at z.
            # Estimate the B8F statistic from the original residual above.
            raw_normal = normal
            ahy = encoding_weight(ahy, differential)
            at_z = encoding_weight(at_z, differential)

            def normal(h):
                return encoding_weight(raw_normal(h), differential)

        return solve_dc(
            self.mode, z, ahy, normal, at_z, lam, frame, v, rho, gain, self.steps, self.attention_mode
        )

    def forward(self, y, mask, coils, rate, venc):
        """Readout IFFT has already been applied. venc is metadata, not an ROI."""
        return self._unroll(y, mask, coils, rate, venc)

    def _unroll(self, y, mask, coils, rate, venc, prior=None, *, final_prior=None):
        """Optional final_prior returns (corrected prior, training-only predictions).

        Keep its auxiliary graph outside the checkpointed CG solve. No captured
        state is mutated when checkpointing recomputes a cascade in backward.
        """
        if prior is not None and final_prior is not None:
            raise ValueError("Use only one prior callback")
        if y.ndim != 7 or y.size(1) != 4:
            raise ValueError("Expected [batch,4,coils,time,z,y,x]")
        if self.attention_mode != "aligned" and (self.training or self.mode != "B8F"):
            raise ValueError("Attention controls are for evaluation of B8F only")
        v = relative_venc(venc, y)
        _, fh = make_sense_ops(coils, decouple_readout=True)
        x = ahy = fh(mask * y)
        outputs, recompute = [], self.recomputing(y)
        for k, cascade in enumerate(self.base.cascades):
            if final_prior is not None and k == len(self.base.cascades) - 1:
                z, aux = final_prior(cascade.denoiser, x, rate)
                op, args = self.solve_prior, (k, z, ahy, mask, coils, rate, v)
            else:
                op, args = self.stage, (k, x, ahy, mask, coils, rate, v, prior)
            if recompute:
                x = checkpoint(op, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                x = op(*args)
            outputs.append(x)
        return (outputs, aux) if final_prior is not None else outputs
