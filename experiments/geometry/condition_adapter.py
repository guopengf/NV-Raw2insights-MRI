"""Acquisition descriptors and residual FiLM shared by the two late cascades.
Use the full acquired binary mask before slicing. For split evaluation pass only the retained mask.
No reference, segmentation, site ID, predicted velocity or clinical outcome is accepted.
"""

import math
from dataclasses import dataclass
import torch
from torch import nn

ORGANS = ("unknown", "Aorta", "PortalVein", "Cerebrovascular", "Carotid", "RenalArtery")
FAMILIES = ("unknown", "gaussian", "pr4d", "pseudo", "uih")
GLOBAL = (
    "log_R_eff",
    "log_effective_to_nominal",
    "has_nominal",
    "log_v1",
    "log_v2",
    "log_v3",
    "log_dx",
    "log_dy",
    "log_dz",
    "log_nt",
    "log_interval",
    "has_rr",
    "log_coils",
    "count_cv",
    *("orientation_%d" % j for j in range(9)),
    "has_verified_orientation",
    "log_rho",
    "log_differential_rho",
    "has_reliability",
)
LOCAL = (
    "log_frame_to_global_R",
    "centre_3",
    "centre_7",
    "inner_fraction",
    "outer_fraction",
    "adjacent_jaccard",
    "max_psf_sidelobe",
)


@dataclass(frozen=True)
class Acquisition:
    anatomy: torch.Tensor  # B
    family: torch.Tensor  # B
    global_: torch.Tensor  # B,G
    local: torch.Tensor  # B,T,L

    def window(self, times):
        ix = torch.as_tensor(times, dtype=torch.long, device=self.local.device)
        return Acquisition(self.anatomy, self.family, self.global_, self.local.index_select(1, ix))

    def to(self, device):
        return Acquisition(*(t.to(device) for t in (self.anatomy, self.family, self.global_, self.local)))


def stack(list_of_acquisitions):
    return Acquisition(
        *(
            torch.cat([getattr(c, k) for c in list_of_acquisitions], 0)
            for k in ("anatomy", "family", "global_", "local")
        )
    )


def index(v, levels):
    return torch.tensor([levels.index(v) if v in levels else 0], dtype=torch.long)


def normlog(v, s):
    x = float(v)
    if not math.isfinite(x) or x <= 0:
        raise ValueError("positive finite values required")
    return max(-4.0, min(4.0, math.log(x / s)))


@torch.no_grad()
def describe(
    mask,
    *,
    anatomy=None,
    family=None,
    nominal_R=None,
    venc_cm_s,
    spacing_xyz_mm,
    coils,
    rr_ms=None,
    verified_orientation=None,
    rho=None,
    rho_diff=None,
):
    """One acquisition or one retained split. No T wrapping at the ends. Store descriptors once."""
    m = torch.as_tensor(mask, device="cpu").float()
    if m.ndim != 3 or min(m.shape[1:]) < 7 or not torch.all((m == 0) | (m == 1)):
        raise ValueError("need T by Z by Y binary sampling, centered k space")
    t, z, y = m.shape
    if len(venc_cm_s) != 3 or len(spacing_xyz_mm) != 3:
        raise ValueError("three directions required")
    n = m.sum((1, 2))
    if min(n) < 1:
        raise ValueError("handle missing frames before reconstruction")
    r = float(z * y / n.mean())
    orient = torch.zeros(3, 3)
    if verified_orientation is not None:
        # Only use a signed orthogonal transform checked against the image coordinate frame.
        orient = torch.as_tensor(verified_orientation, dtype=torch.float32)
        if orient.shape != (3, 3) or not torch.allclose(orient.T @ orient, torch.eye(3), atol=1.0e-4):
            raise ValueError("invalid direction frame")
    qual = rho is not None and rho_diff is not None
    g = [
        normlog(r, 30),
        normlog(r, nominal_R) if nominal_R is not None else 0.0,
        float(nominal_R is not None),
        *[normlog(x, 100.0) for x in venc_cm_s],
        *[normlog(x, 2.0) for x in spacing_xyz_mm],
        normlog(t, 20.0),
        normlog(rr_ms / t, 50.0) if rr_ms is not None else 0.0,
        float(rr_ms is not None),
        normlog(coils, 10.0),
        float(n.std(unbiased=False) / n.mean()),
        *orient.flatten().tolist(),
        float(verified_orientation is not None),
        normlog(max(float(rho), 1.0e-6), 0.02) if qual else 0.0,
        normlog(max(float(rho_diff), 1.0e-6), 0.05) if qual else 0.0,
        float(qual),
    ]
    z0, y0 = z // 2, y // 2
    rad2 = (((torch.arange(z) - z0) / z) ** 2)[:, None] + (((torch.arange(y) - y0) / y) ** 2)[None, :]

    def box(half):
        return m[:, z0 - half : z0 + half + 1, y0 - half : y0 + half + 1].mean((1, 2))

    overlap = torch.zeros_like(n)
    count = torch.zeros_like(n)
    if t > 1:
        inter = (m[:-1] * m[1:]).sum((1, 2))
        ov = inter / (n[1:] + n[:-1] - inter)
        overlap[:-1] += ov
        overlap[1:] += ov
        count[:-1] += 1
        count[1:] += 1
    psf = torch.fft.ifft2(m, norm="forward").abs() / n[:, None, None]
    psf[:, 0, 0] = 0.0
    h = torch.stack(
        [
            (n.mean() / n).log(),
            box(1),
            box(3),
            m[:, rad2 <= 0.10**2].sum(1) / n,
            m[:, rad2 > 0.30**2].sum(1) / n,
            overlap / count.clamp_min(1.0),
            psf.amax((1, 2)),
        ],
        1,
    )
    assert len(g) == len(GLOBAL) and h.shape == (t, len(LOCAL)) and torch.isfinite(h).all()
    return Acquisition(
        index(anatomy, ORGANS), index(family, FAMILIES), torch.tensor([g], dtype=torch.float32), h[None]
    )


class ConditionAdapter(nn.Module):
    """Independent from the clinical decoder. Share one residual FiLM in cascades 7 and 8.
    k is zero-based. The global descriptor and the local one are broadcast, never spatially tiled.
    Pass force_unknown=True for metadata dropout or missing-class ablation.
    """

    def __init__(self, channels=64, hidden=16):
        super().__init__()
        self.organ = nn.Embedding(len(ORGANS), 4, padding_idx=0)
        self.family = nn.Embedding(len(FAMILIES), 4, padding_idx=0)
        self.stage = nn.Embedding(2, 2)
        d = len(GLOBAL) + len(LOCAL) + 10
        self.film = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, 2 * channels))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def params_for(self, c, k, force_unknown=False):
        if k not in (6, 7):
            raise ValueError("only stage 7 and 8")
        b, t, _ = c.local.shape
        idx = torch.full_like(c.anatomy, k - 6)
        a = c.anatomy
        m = c.family
        if force_unknown:
            a, m = torch.zeros_like(a), torch.zeros_like(m)
        elif self.training:
            a = torch.where(torch.rand(a.shape, device=a.device) < 0.25, 0, a)
            m = torch.where(torch.rand(m.shape, device=m.device) < 0.25, 0, m)
        g = torch.cat([self.organ(a), self.family(m), self.stage(idx), c.global_], 1)
        v = self.film(torch.cat([g[:, None, :].expand(b, t, -1), c.local], -1)).transpose(1, 2)
        a, d = v.tanh().chunk(2, dim=1)
        return (0.1 * a[..., None, None, None], 0.05 * d[..., None, None, None])

    @staticmethod
    def modulate(f, p):
        a, b = p
        assert f.shape[:3] == a.shape[:3]
        return f * (1 + a.to(f.dtype)) + b.to(f.dtype)

    def denoise(self, denoiser, x, usrate, c, k):
        """Call in place of denoiser(x,usrate=rate) inside a new unroll. Explicit c is checkpoint-safe."""
        if k not in (6, 7):
            return denoiser(x, usrate=usrate)
        from models.flowmodl import to_real, to_complex, _spatial_conv

        r = to_real(x)
        assert not denoiser.use_cascade_film and usrate is not None
        coeff = self.params_for(c, k)
        with torch.autocast(device_type=r.device.type, dtype=torch.bfloat16, enabled=denoiser.use_amp):
            h = _spatial_conv(denoiser.head, r)
            g, b = denoiser._film_params(usrate, None, h.shape[0], h.device, h.dtype)

            def both(f):
                return self.modulate(f * (1.0 + g) + b, coeff)

            h = both(h)
            for layer in denoiser.blocks:
                h = both(layer(h))
            change = _spatial_conv(denoiser.tail, h)
        return to_complex(r + change.float())
