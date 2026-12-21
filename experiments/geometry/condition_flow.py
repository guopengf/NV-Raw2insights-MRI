"""Condition inference and randomly initialized ablations on hybrid-domain 4D Flow tiles.

Run with experiments/geometry, experiments/phase_cg and the repository on PYTHONPATH.
The forward path never receives a reference, vessel mask or patient identifier.
"""

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from condition_adapter import ConditionAdapter, describe
from floor_policy import schedule
from f_heads import MeasuredQueries, build_heads, dense
from model import JointUnroll, conjugate_gradient, make_sense_ops
from phase_matching import PhaseMatching
from velocity_cg import VelocityUnroll, relative_venc

STAGES = {
    "S0": "FlowMoDL",
    "S1": "+ CUT",
    "S2": "+ B8F",
    "S3": "+ F3 and residual supervision",
    "S4": "+ common/differential CG",
    "S5": "+ joint acquisition FiLM",
    "S6": "+ optional phase transport (OFM-TVS)",
}
FORMAT = "4dflow-condition-scratch-v1"
FLOOR_FORMAT = "4dflow-condition-floor-v2"
ADAPTIVE_FORMAT = "4dflow-condition-adaptive-v1"


def stage_floors(value):
    """Accept one lower bound or one per cascade. No trainable or reference coefficients."""
    if isinstance(value, (float, int)):
        value = [value] * 8
    if not isinstance(value, (list, tuple)) or len(value) != 8:
        raise ValueError("Expected one or eight regularization floors")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in value):
        raise ValueError("Invalid regularization floor")
    return tuple(map(float, value))


@torch.no_grad()
def reliability(y, mask, coils):
    """A fixed 30-step unregularized probe, independent of trainable weights."""
    f, adj = make_sense_ops(coils, decouple_readout=True)
    rhs = adj(mask * y)
    x = conjugate_gradient(lambda u: adj(mask * f(u)), rhs, torch.zeros_like(rhs), 30)
    err = mask * f(x) - y
    den = y.norm()
    diff = (y[:, 1:] - y[:, :1]).norm()
    if not (den > 0 and diff > 1.0e-8 * den):
        raise ValueError("Missing total or differential signal")
    v = torch.stack([err.norm() / den, (err[:, 1:] - err[:, :1]).norm() / diff])
    if not torch.isfinite(v).all():
        raise ValueError("Nonfinite input residual")
    return dict(zip(["rho", "rho_diff"], v.tolist()))


class InferenceAnchor(nn.Module):
    """Only used for existing epoch-40 portable files. Never constructed for scratch runs."""

    def __init__(self, stage):
        super().__init__()
        self.lam_raw = nn.Parameter(stage.lam_raw.detach().clone(), requires_grad=False)
        self.lam_mlp = copy.deepcopy(stage.lam_mlp).requires_grad_(False)

    def forward(self, rate):
        u = rate.float().reshape(-1, 1)
        return F.softplus(self.lam_raw + self.lam_mlp(torch.log(u)).reshape(-1)).view(-1, 1, 1, 1, 1, 1)


def metadata(desc, geom, mask, rate, venc, coils, quality):
    if not desc:
        raise ValueError("The acquisition descriptor is required")
    full = torch.as_tensor(desc["mask"]).detach().cpu()
    times = list(desc["ts"])
    if tuple(full.shape) != (geom["nt"], *mask.shape[4:6]) or len(times) != mask.size(3):
        raise ValueError("Expected complete T,Z,Y mask and current tile times")
    if (
        min(times) < 0
        or max(times) >= full.size(0)
        or not torch.equal(full[times], mask[0, 0, 0, :, :, :, 0].cpu())
    ):
        raise ValueError("Mask and current tile disagree")
    return (
        describe(
            full,
            anatomy=desc.get("anatomy"),
            family=desc.get("family"),
            nominal_R=desc.get("nominal_R", float(rate.item())),
            venc_cm_s=venc.flatten().tolist(),
            spacing_xyz_mm=desc["spacing_xyz_mm"],
            coils=coils.size(1),
            rr_ms=desc.get("rr_ms"),
            verified_orientation=desc.get("verified_orientation"),
            **quality,
        )
        .window(times)
        .to(mask.device)
    )


class ConditionFlow(nn.Module):
    def __init__(self, spec, *, legacy=False):
        super().__init__()
        if spec["stage"] not in STAGES:
            raise ValueError("Unknown stage")
        level = int(spec["stage"][1:])
        if legacy and level not in (4, 5):
            raise ValueError("Anchor route requires Dual or Condition")
        self.lambda_floor = stage_floors(spec.get("lambda_floor", 0.0))
        if any(self.lambda_floor) and (
            legacy or level < 4 or spec.get("format") not in (FLOOR_FORMAT, ADAPTIVE_FORMAT)
        ):
            raise ValueError("A reliability-triggered floor requires a versioned S4-S6 model")
        if spec.get("format") == FLOOR_FORMAT and "lambda_floor" not in spec:
            raise ValueError("Missing regularization floor")
        self.adaptive = spec.get("format") == ADAPTIVE_FORMAT
        if self.adaptive and (self.lambda_floor != (0.05,) * 8 or legacy or level < 4):
            raise ValueError("Adaptive v1 needs the 0.05 base floor and a non-legacy S4-S6")
        self.spec = copy.deepcopy(spec)
        self.design = spec["design"]
        self.level = level
        self.limits = spec["limits"]
        self.differential = spec["differential"]
        if not all(
            math.isfinite(v) and v > 0
            for v in (self.limits["rho"], self.limits["rho_diff"], self.differential)
        ):
            raise ValueError("Invalid route threshold or weight")
        self.base = VelocityUnroll("B8F", spec) if level >= 2 else JointUnroll((False, False, False), spec)
        self.steps = self.base.steps
        self.head = build_heads(self.design, ["F3"], "cpu")["F3"] if level >= 3 else None
        self.film = ConditionAdapter() if level >= 5 else None
        self.transport = (
            PhaseMatching(**spec["transport"], recompute=self.base.recompute) if level >= 6 else None
        )
        self.anchors = nn.ModuleList(InferenceAnchor(s) for s in self.base.base.cascades) if legacy else None

    @property
    def flow_gain(self):
        return getattr(self.base, "flow_gain", None)

    def _apply_block(self, op, *args):
        if self.training and self.base.recompute and torch.is_grad_enabled():
            # Metadata dropout must be identical on activation recomputation.
            return checkpoint(op, *args, use_reentrant=False, preserve_rng_state=True)
        return op(*args)

    def _f3(self, z, y, m, venc, geom, f, adj, step):
        q = MeasuredQueries(y, m, f(z), venc, geom, self.design)
        if not q.ids.numel():
            raise ValueError("F3 requires an undersampled input")

        def block(ids):
            return self.head(q.nearest(ids), like=q.k[ids])

        vals = [self._apply_block(block, ids) for ids in q.ids.split(self.design["chunk"])]
        delta = torch.zeros_like(q.k).index_copy_(0, q.ids, torch.cat(vals))
        aux = None
        if self.training:
            ids, w = q.sample(self.design["points_per_step"], self.design["seed"] + step + 1)
            aux = (ids, w, q.k.detach()[ids], delta[ids])
        return z + adj(dense(delta, y.shape)), aux

    def forward(
        self, y, mask, coils, rate, venc, *, nt, fov, descriptor=None, step=0, seed=2026, details=False
    ):
        """Return a complex image, optionally with acquisition diagnostics. Use training_path for loss."""
        outputs, aux = self.training_path(
            y, mask, coils, rate, venc, nt=nt, fov=fov, descriptor=descriptor, step=step, seed=seed
        )
        return (outputs[-1], aux["measurements"]) if details else outputs[-1]

    def training_path(self, y, mask, coils, rate, venc, *, nt, fov, descriptor=None, step=0, seed=2026):
        if self.training and self.anchors is not None:
            raise RuntimeError("The legacy checkpoint is inference-only")
        if (
            y.ndim != 7
            or y.shape[:2] != (1, 4)
            or not y.is_complex()
            or tuple(mask.shape) != (1, 1, 1, *y.shape[3:6], 1)
        ):
            raise ValueError("Expected one [1,4,C,T,Z,Y,X] tile and a shared binary mask")
        if (
            tuple(coils.shape) != (1, y.size(2), *y.shape[4:])
            or not coils.is_complex()
            or not torch.all((mask == 0) | (mask == 1))
            or rate.numel() != 1
            or not torch.all(torch.isfinite(rate) & (rate > 0))
        ):
            raise ValueError("Invalid shared coil maps, mask or acceleration")
        if nt < y.size(3) or len(fov) != 3 or not all(math.isfinite(v) and v > 0 for v in fov):
            raise ValueError("Invalid geometry")
        geom = dict(nt=int(nt), fov=list(map(float, fov)))
        y = torch.where(mask.bool(), y, 0.0)
        v = relative_venc(venc, y)
        qual = reliability(y, mask, coils) if self.level >= 4 else {}
        active = any(value > self.limits[k] for k, value in qual.items())
        aux = {"measurements": dict(trigger=active, **qual)}
        floors = self.lambda_floor
        if self.adaptive:
            q, floors = schedule(qual, self.limits)
            if active != (q > 1.0):
                raise RuntimeError("Inconsistent measurement trigger")
            aux["measurements"].update(q=q, floor_first=floors[0], floor_last=floors[-1])
        if self.level < 2:
            return self.base(y, mask, coils, rate), aux
        cond = metadata(descriptor, geom, mask, rate, venc, coils, qual) if self.film else None
        f, adj = make_sense_ops(coils, decouple_readout=True)
        x = ahy = adj(y * mask)
        outputs = []
        for k, stage in enumerate(self.base.base.cascades):

            def denoise(a, den=stage.denoiser, k=k):
                if self.film and k >= 6:
                    return self.film.denoise(den, a, rate, cond, k)
                return den(a, usrate=rate)

            z = self._apply_block(denoise, x)
            if k == 7 and self.head is not None:
                z, aux["f3"] = self._f3(z, y, mask, venc, geom, f, adj, step)
            if k == 7 and self.transport is not None:
                rng = torch.Generator(device=z.device).manual_seed(seed)
                noise = torch.randn(z[:, 1:].shape, device=z.device, dtype=z.real.dtype, generator=rng)
                z, aux["path"] = self.transport(z, ahy, ahy - adj(mask * f(z)), rate, venc, noise=noise)

            def solve(prior, k=k):
                anchor = self.anchors[k] if active and self.anchors is not None else None
                return self.base.solve_prior(
                    k,
                    prior,
                    ahy,
                    mask,
                    coils,
                    rate,
                    v,
                    differential=self.differential if active else 1.0,
                    anchor=anchor,
                    lambda_floor=floors[k] if active else 0.0,
                )

            x = self._apply_block(solve, z)
            outputs.append(x)
        return outputs, aux

    @classmethod
    def load(cls, path, device="cpu"):
        """Strict loader for local Condition_Dual_epoch01.pt, Dual_epoch40.pt and scratch or floor snapshots."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        legacy = ck.get("format") == "4dflow-mode-condition-v1"
        if legacy:
            level = {"DC": "S5", "Dual": "S4"}.get(ck["arm"])
            if level is None:
                raise ValueError("Expected a Dual or Condition file")
            spec = dict(
                ck["config"], stage=level, limits=ck["limits"], differential=1 / 16, design=ck["design"]
            )
            state = {}
            for key, tensor in ck["model"].items():
                dest = (
                    key.removeprefix("base.e1.").removeprefix("adapter.").replace("base.anchors.", "anchors.")
                )
                if dest in state:
                    raise ValueError("Duplicate key in portable file")
                state[dest] = tensor
        else:
            spec = dict(ck["model_config"])
            if (
                spec.get("format") not in (FORMAT, FLOOR_FORMAT, ADAPTIVE_FORMAT)
                or ck["experiment"] != spec["stage"]
            ):
                raise ValueError("Expected a matching Condition snapshot")
            state = ck["model"]
        if torch.device(device).type != "cuda" or not torch.cuda.is_bf16_supported():
            spec["amp_bf16"] = False
        net = cls(spec, legacy=legacy)
        net.load_state_dict(state, strict=True)
        return net.to(device).eval().requires_grad_(False)
