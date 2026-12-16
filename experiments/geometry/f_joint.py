"""One pretrained, jointly optimized velocity-aware FlowMoDL with a measured-neighbor head."""
from contextlib import nullcontext
from functools import partial
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from f_full import scan_meta
from f_heads import MeasuredQueries, build_heads, dense, flat, residual_loss, settings
from f_model import FrozenFlow
from full_data import FullReader
from model import make_sense_ops, objective
from scripts.temporal_full import full_budget
from setup_run import CONFIG, setup, windows_for
from trainer import locked, run
from transfer import construct
from windows import GUARD, atomic_save, sha256
from workflow import compute_device, freeze, parser, provenance

from experiments.paper.common import distributed

NAME = "B8F_F3"
WORLD, RANK, LOCAL_RANK = distributed.environment()  # (1, 0, 0) unless started by torchrun
RECIPE = CONFIG / "joint_f3.json"


class JointReader(FullReader):
    """Stream complete Train windows, keeping scan geometry with each sample."""

    def __init__(self, cfg, device, metadata, world=1, rank=0):
        super().__init__(cfg, device, world, rank)
        self.metadata = metadata

    def train_batches(self, group, seed, epoch, skip, use_cut):
        for key, batch in super().train_batches(group, seed, epoch, skip, use_cut):
            batch["geometry"] = self.metadata[key]
            yield key, batch


class JointFlow(nn.Module):
    """Same parameter keys and reconstruction as the inference-only FrozenFlow."""

    def __init__(self, base, head, design):
        super().__init__()
        self.base = base
        self.head = head
        self.design = design
        self.steps = base.steps

    @property
    def backbone(self):
        # The differential learning rate applies only to the original 136 tensors.
        return self.base.base

    @property
    def flow_gain(self):
        return self.base.flow_gain

    def forward(self, y, mask, coils, rate, venc, meta, *, step):
        # No target or ROI enters the reconstruction. Compute the dense correction
        # on the entire missing support, exactly as in the exported model.
        y = torch.where(mask.bool(), y, 0.)
        f, adj = make_sense_ops(coils, decouple_readout=True)
        design = self.design
        recompute = self.base.recomputing(y)

        def apply(op, *args):
            if recompute:
                return checkpoint(op, *args, use_reentrant=False, preserve_rng_state=False)
            return op(*args)

        def final_prior(denoiser, x, r):
            z = apply(lambda signal: denoiser(signal, usrate=r), x)
            q = MeasuredQueries(y, mask, f(z), venc, meta, design)
            if not q.ids.numel():
                raise ValueError("F3 requires an undersampled mask")

            def block(ids):
                return self.head(q.nearest(ids), like=q.k[ids])

            # One index_copy avoids a chain of full-volume CopySlices in backward.
            blocks = [apply(block, ids) for ids in q.ids.split(design["chunk"])]
            delta = torch.zeros_like(q.k).index_copy_(0, q.ids, torch.cat(blocks))
            corrected = z + adj(dense(delta, y.shape))
            # Only the auxiliary supervision is subsampled. Its target is fixed
            # for this step; both the predicted residual and final CG stay live.
            ids, w = q.sample(design["points_per_step"], design["seed"] + step + 1)
            return corrected, (ids, w, q.k.detach()[ids], delta[ids])

        return self.base._unroll(y, mask, coils, rate, venc, final_prior=final_prior)


def joint_step(net, batch, criterion, t, epoch, step, use_cut):
    predictions, (ids, w, prior, delta) = net(
        *batch["inputs"], batch["venc"], batch["geometry"], step=step
    )
    supervised, parts = objective(predictions, batch, criterion, t, epoch, step, use_cut)
    target = flat(batch["full"])[ids] - prior
    residual, _, _ = residual_loss(target, delta, w, net.design)
    total = supervised + t["residual_weight"] * residual
    if RANK == 0 and (step == 0 or (step + 1) % t["log_every"] == 0):
        print(f"R={batch['R']:.3f} {batch['method']} recon+CUT={supervised.item():.6f} "
              f"F3_aux={residual.item():.6f}", flush=True)
    return total, parts


def configure(cfg, recipe):
    if (recipe["base"], recipe["head"]) != ("B8F", "F3"):
        raise ValueError("This entrypoint trains one B8F + F3 model")
    cfg["experiments"][NAME] = NAME  # Enable the existing CUT objective and full targets.
    cfg["training"].update(
        freeze_backbone=False, lr=recipe["backbone_lr"], new_lr=recipe["additions_lr"],
        residual_weight=recipe["residual_weight"]
    )
    design = settings()
    cfg["joint_f3"] = {key: design[key] for key in (
        "seed", "nearest", "points_per_step", "low_radius", "loss", "chunk"
    )}
    cfg["joint_f3"]["models"] = {"F3": design["models"]["F3"]}
    if design["seed"] != cfg["seed"]:
        raise ValueError("Inconsistent seeds")


def build(cfg, name, device, initialize=True, *, teacher=None):
    if name != NAME or cfg["training"]["freeze_backbone"]:
        raise ValueError("Expected a single unfrozen model")
    if initialize and not teacher:
        raise ValueError("Supply the original pretrained FlowMoDL checkpoint")
    base, spec, _ = construct(cfg, "velocity", device, initialize, teacher)
    design = cfg["joint_f3"]
    head = build_heads(design, ["F3"], device)["F3"]
    net = JointFlow(base, head, design)
    count = sum(p.numel() for p in net.parameters())
    if count != 1293712 or not all(p.requires_grad for p in net.parameters()):
        raise ValueError("Unexpected parameter count or frozen weights")
    return net, spec, count


def export(path, cfg, sig):
    # The inference format is shared with the old frozen experiments. This says
    # nothing about the training policy; all three components are saved here.
    state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
    if state["experiment"] != NAME or state["signature"] != sig or state["partial"]:
        raise ValueError("Expected a complete joint checkpoint")
    joint, _, _ = build(cfg, NAME, torch.device("cpu"), initialize=False)
    joint.load_state_dict(state["model"], strict=True)
    model = FrozenFlow(joint.base, joint.head, "F3", joint.design)
    bundle = model.export(state["model_config"], state["step"])
    bundle.update(training="joint_finetune", signature=sig)
    atomic_save(bundle, path / "F3.pt")


def train_one(cfg, root, groups, device, reader, sig, *, teacher=None, resume=False, pause_step=None,
              world=1, rank=0):
    path = GUARD.directory(root / NAME)
    # Under torchrun rank 0 owns the run directory: it alone holds the lock and writes files.
    with locked(path) if rank == 0 else nullcontext():
        if (path / "last.pt").exists() != resume:
            raise ValueError("Use --resume with an existing last.pt or choose a new --name")
        run(root, cfg, groups, NAME, device, reader, sig, pause_step=pause_step,
            factory=partial(build, teacher=teacher), loss_step=joint_step, world=world, rank=rank)
        if rank == 0 and (path / "done.json").is_file():
            export(path, cfg, sig)
            print("Inference checkpoint", path / "F3.pt", flush=True)


def main():
    os.umask(0o077)
    recipe = json.loads(RECIPE.read_text())
    p = parser(__doc__, variants=False)
    p.allow_abbrev = False
    p.set_defaults(profile="full", name="joint_f3", scratch=False, config=CONFIG / "experiments.json")
    p.add_argument("--teacher", type=Path, default=os.getenv("FLOW_TEACHER"),
                   help="Original FlowMoDL checkpoint used to initialize the backbone")
    p.add_argument("--epochs", type=int, default=recipe["epochs"])
    p.add_argument("--x-slices", type=int, default=recipe["x_slices"])
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--checkpoint-above", type=int, default=0, metavar="N",
                   help="Skip activation checkpointing for windows of at most N = coils*z*y elements (faster, "
                        "more memory, same gradients). 176000 fits 80 GB GPUs at T=6, X=8. Default: always checkpoint")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pause-step", type=int, help="Save then stop at this absolute update")
    p.add_argument("--check-inputs", action="store_true",
                   help="Validate teacher, Train input files and geometry, then exit")
    args = p.parse_args()
    if args.check_inputs and (args.plan or args.resume):
        p.error("Run --check-inputs separately from --plan and --resume")
    cfg, _, root, pairs = setup(args)
    configure(cfg, recipe)
    if args.checkpoint_above:
        cfg["model"]["checkpoint_above"] = args.checkpoint_above
    updates = full_budget(cfg, pairs)
    if WORLD > 1:
        # One update averages the gradient of WORLD windows, one per GPU; each GPU reads ceil(cases / WORLD) cases.
        if args.plan or args.check_inputs:
            p.error("Run --plan and --check-inputs as a single process")
        updates = -(-len(pairs) // WORLD) * cfg["data"]["samples_per_case"]
    t = cfg["training"]
    total = t["epochs"] * updates
    if args.pause_step is not None and not 1 <= args.pause_step <= total:
        p.error("--pause-step must be within the total update budget")
    if RANK == 0:
        shared = f" on {WORLD} GPUs ({WORLD} windows per update)" if WORLD > 1 else ""
        print(f"ONE joint model | {len(pairs)} Train x {cfg['data']['samples_per_case']} windows "
              f"= {updates} steps/epoch x {t['epochs']} epochs = {total} updates{shared} | "
              f"T={cfg['data']['frames']} X={cfg['data']['x_slices']}")
        print(f"FlowMoDL (unfrozen) lr={t['lr']} | velocity CG + nearest residual lr={t['new_lr']} "
              "| gaussian, pr4d, pseudo, uih | continuous R in [10,50]")
        print("Run directory", root / NAME, "| HDF5 store", os.getenv("FLOW_H5_ROOT") or "off (raw .mat)", flush=True)
    if args.plan:
        print("Trainable parameters", build(cfg, NAME, torch.device("cpu"), False)[2])
        return
    if not args.resume and not (args.teacher and args.teacher.is_file()):
        p.error("Set FLOW_TEACHER or --teacher to the original FlowMoDL checkpoint")
    groups = windows_for(cfg, args, root, pairs)
    metadata = {c["case_id"]: scan_meta(c) for c in groups["train"]}
    if args.check_inputs:
        build(cfg, NAME, torch.device("cpu"), teacher=args.teacher)
        print("Verified original FlowMoDL and Train file presence + geometry", len(metadata))
        return

    if WORLD > 1:
        device = torch.device("cuda", LOCAL_RANK)
        distributed.initialize(WORLD, RANK, LOCAL_RANK)
    else:
        device = compute_device(args.device)
    spec = provenance(cfg, args)
    if WORLD > 1:
        spec["world"] = WORLD  # the update budget depends on it; a resume with another GPU count is refused
    if args.resume:
        if not (root / NAME / "last.pt").is_file():
            p.error("No joint-model checkpoint for --resume")
        expected = json.loads((root / "run.json").read_text())["teacher_sha256"]
        if args.teacher and sha256(args.teacher) != expected:
            p.error("The supplied teacher differs from the original initialization")
    else:
        expected = sha256(args.teacher)
    here = Path(__file__).resolve().parent
    sources = [here / n for n in ("f_joint.py", "f_full.py", "f_heads.py", "head.py", "f_model.py")]
    sources += [here.parent / "temporal" / n for n in ("observations.py", "transfer.py", "setup_run.py")]
    sources += [here.parents[1] / "scripts" / "temporal_full.py"]
    spec.update(teacher_sha256=expected, joint_sources={p.name: sha256(p) for p in sources})
    if RANK == 0:
        sig = freeze(root, spec)
    if WORLD > 1:
        torch.distributed.barrier()  # run.json is written (or verified) by rank 0 before the others read it
        if RANK:
            if json.loads((root / "run.json").read_text()) != json.loads(json.dumps(spec)):
                raise RuntimeError("Ranks disagree on code, config, cohort or inputs")
            sig = {"run": sha256(root / "run.json")}
    reader = JointReader(cfg, device, metadata, WORLD, RANK)
    train_one(cfg, root, groups, device, reader, sig, teacher=args.teacher,
              resume=args.resume, pause_step=args.pause_step, world=WORLD, rank=RANK)


if __name__ == "__main__":
    main()
