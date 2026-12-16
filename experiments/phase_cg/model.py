"""Eight-stage joint 4D Flow unroll. All images are complex [B,E,T,Z,Y,X]."""
import importlib.util
import math
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import yaml

ROOT = Path(os.environ.get("MRI_REPO", Path(__file__).resolve().parents[2])).resolve()
VENDOR = ROOT / "experiments/paper/vendor"
FLOW = VENDOR / "FlowMoDL"
# Keep our local train.py ahead of the identically named vendor entrypoint.
sys.path[1:1] = [str(FLOW), str(ROOT)]
from models.flowmodl import FlowMoDL
from losses import CompositeFlowLoss
from utils.sense import conjugate_gradient, make_sense_ops
from utils.metrics import compute_nrmse, compute_velocity_metrics, extract_velocity


def local_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plane = local_module("phase_planes", ROOT / "scripts/models/flowvn_mixer.py")
cut = local_module("cut_difference", VENDOR / "CUT-4DFlow/src/training/loss.py")


def coordinates(z):
    """The phase frame remains fixed throughout each CG solve."""
    a = z.abs()
    unit = z / torch.where(a > 0, a, torch.ones_like(a))
    norm2 = a.square().sum(1, keepdim=True)
    norm2 = torch.where(norm2 > 0, norm2, torch.ones_like(norm2))
    rms2 = a.square().mean((1, 2, 3, 4, 5), keepdim=True).clamp_min(1e-12)
    weak2 = a.amin(1, keepdim=True).square()
    gate = weak2 / (weak2 + 0.05**2 * rms2)
    return unit, a, norm2, gate, rms2


def project(frame, h):
    """Rank-three real orthogonal projection at voxels with four nonzero signals."""
    u, a, norm2, _, _ = frame
    t = (u.conj() * h).imag
    return 1j * u * (t - a * (a * t).sum(1, keepdim=True) / norm2)


def phase_energy(frame, residual, ahy):
    def energy(x):
        return x.abs().square().sum((1, 2, 3, 4, 5), keepdim=True)

    weighted = frame[3] * residual
    denom = (energy(weighted) + 1e-10 * energy(ahy)).clamp_min(1e-20)
    return (energy(project(frame, weighted)) / denom).clamp(0, 1)


def apply_plane(x, conv, outside):
    # Fold one of T,Z,Y,X into batch. The other three axes enter K^T phi(Kx).
    order = [0, outside, 1] + [i for i in range(2, 6) if i != outside]
    ordered = x.permute(*order)
    y = conv(ordered.flatten(0, 1))
    return y.reshape(ordered.shape).permute(*[order.index(i) for i in range(6)])


class AngleUpdate(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.ModuleList(
            plane.FlowVNPlaneRegularizer(in_channels=10, features=8) for _ in range(4)
        )
        self.output = nn.Linear(10, 3)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, prior):
        u, a, norm2, gate, rms2 = coordinates(prior)
        q = u[:, 1:] * u[:, :1].conj()
        features = torch.cat((gate * q.real, gate * q.imag, torch.log1p(a / rms2.sqrt())), 1)
        mixed = sum(apply_plane(features, op, d) for d, op in enumerate(self.filters, 2)) / 4
        theta = 0.25 * gate * self.output(mixed.movedim(1, -1)).movedim(-1, 1).tanh()
        angles = torch.cat((torch.zeros_like(theta[:, :1]), theta), 1)
        angles = angles - (a.square() * angles).sum(1, keepdim=True) / norm2
        return prior * torch.complex(angles.cos(), angles.sin())


class JointUnroll(nn.Module):
    def __init__(self, flags, config):
        super().__init__()
        mixer, directional, _ = flags
        native = yaml.safe_load((FLOW / "configs/model/flowmodl.yaml").read_text())
        native.pop("_target_")
        self.steps = config["cg_steps"]
        self.recompute = config["activation_checkpointing"]
        self.checkpoint_above = config.get("checkpoint_above", 0)
        native.update(use_amp=config["amp_bf16"], use_checkpointing=False, dc_iters=self.steps)
        # Always initialise the entire baseline before creating optional layers.
        self.base = FlowMoDL(**native)
        k = len(self.base.cascades)
        assert k == 8 and len({id(s.denoiser) for s in self.base.cascades}) == 8
        self.rotations = nn.ModuleList(AngleUpdate() for _ in range(k)) if mixer else None
        self.logit = nn.Parameter(torch.zeros(k, 3)) if directional else None

    def recomputing(self, y):
        """Checkpointing recomputes every cascade in backward (about 1.5x the time) to save memory. Gradients
        are the same either way, so it is only used for windows above checkpoint_above = coils * z * y."""
        return self.training and self.recompute and y.size(2) * y.size(4) * y.size(5) > self.checkpoint_above

    def stage(self, k, x, ahy, mask, coils, rate):
        f, fh = make_sense_ops(coils, decouple_readout=True)
        normal = lambda v: fh(mask * f(v))
        stage = self.base.cascades[k]
        z = stage.denoiser(x, usrate=rate)
        if self.rotations is not None:
            z = self.rotations[k](z)
        lam = stage._effective_lam(rate, z)
        rhs = ahy + lam * z
        if self.logit is None:
            return conjugate_gradient(lambda v: normal(v) + lam * v, rhs, z, self.steps)

        frame = coordinates(z)
        at_z = normal(z)
        s = phase_energy(frame, ahy - at_z, ahy)
        b, c, d = self.logit[k]
        r = rate.reshape(-1, 1, 1, 1, 1, 1)
        rho = torch.exp(math.log(4) * torch.tanh(b + c * torch.log(r / 30) + d * (2 * s - 1)))
        delta = lam * (rho - 1) * frame[3]

        def lhs(v):
            # Reuse the initial normal product. The author CG uses real dot products.
            ata = at_z if v is z else normal(v)
            return ata + lam * v + delta * project(frame, v)

        # P_z z = 0 so the original right-hand side remains valid.
        return conjugate_gradient(lhs, rhs, z, self.steps)

    def forward(self, y, mask, coils, rate):
        # y has already undergone readout IFFT. Never apply a second inverse transform.
        _, fh = make_sense_ops(coils, decouple_readout=True)
        x = ahy = fh(mask * y)
        outputs = []
        for k in range(len(self.base.cascades)):
            args = (k, x, ahy, mask, coils, rate)
            if self.recomputing(y):
                x = checkpoint(self.stage, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                x = self.stage(*args)
            outputs.append(x)
        return outputs


def difference_loss(pred, full, mask, coils):
    """Training only. Pool B and X in the normalisation for each encoding difference."""
    f, _ = make_sense_ops(coils, decouple_readout=True)
    if mask.size(1) != 1 or mask.size(-1) != 1:
        raise ValueError("The mask must be shared across encodings and readout")
    complement = 1 - mask.float()

    def pack(k):
        return (k * complement).movedim(-1, 1).flatten(0, 1)

    return cut.velocity_difference_loss(pack(f(pred)), pack(full))


def criterion_for(config):
    params = yaml.safe_load((FLOW / "configs/loss/composite.yaml").read_text())
    params.pop("_target_")
    # PyYAML treats 1e-8 as a string. Hydra in the author entrypoint casts this.
    for key in ("eps_rel", "eps_ang"):
        params[key] = float(params[key])
    for key in ("vel_warmup_start", "vel_warmup_epochs", "ang_warmup_start", "ang_warmup_epochs"):
        params[key] = config[key]
    return CompositeFlowLoss(**params)


def objective(predictions, batch, criterion, config, epoch, step, enable_cut):
    tau = step * config["tau_multiplier"]
    k = len(predictions)
    target, venc = batch["target"], batch["venc"]
    base = criterion(predictions, target, tau=tau, K=k, target_velocity=extract_velocity(target, venc),
                     segmask=batch["roi"], v_enc=venc, epoch=epoch)
    aux = base.new_zeros(())
    if enable_cut:
        aux = difference_loss(predictions[-1], batch["full"], batch["mask"], batch["coils"])
    # Keep the auxiliary weight relative to the sum of stage weights throughout training.
    weighted = config["cut_weight"] * sum(math.exp(-tau * i) for i in range(k)) * aux
    return base + weighted, torch.stack([base.detach(), aux.detach(), weighted.detach()])


@torch.no_grad()
def metrics(pred, batch):
    target, venc, roi = batch["target"], batch["venc"], batch["roi"]
    rel, ang = compute_velocity_metrics(extract_velocity(pred, venc), extract_velocity(target, venc), roi)
    mag = compute_nrmse(pred.abs(), target.abs(), roi)
    vals = torch.stack([rel, ang, mag])
    if not torch.isfinite(vals).all():
        raise FloatingPointError("Nonfinite development metric")
    return dict(zip(("relerr", "ang_deg", "nrmse"), vals.tolist()))
