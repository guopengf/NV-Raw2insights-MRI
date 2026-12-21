"""Independent, matched training from scratch. No teacher or pretrained weights."""

from contextlib import nullcontext
import json
import os
from pathlib import Path

import torch

from condition_flow import ADAPTIVE_FORMAT, FLOOR_FORMAT, FORMAT, STAGES, ConditionFlow
from f_full import scan_meta
from f_heads import flat, residual_loss, settings
from full_data import FullReader
from model import ROOT, objective
from scripts.temporal_full import full_budget
from trainer import locked, run
from windows import GUARD, read_params, sha256
from workflow import check_sources, compute_device, freeze, load_dataset, parser, provenance, read_config

from experiments.paper.common import distributed

WORLD, RANK, LOCAL_RANK = distributed.environment()  # (1, 0, 0) unless started by torchrun

RECIPE = ROOT / "configs/temporal/condition_scratch.json"
DEFAULTS = tuple(name for name in STAGES if name != "S6")


def add_floor_options(p, *, scratch=False):
    """Use the same default for both training entry points. Inference reads the saved format."""
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--adaptive", dest="floor_format", action="store_const", const=ADAPTIVE_FORMAT,
        help="Use reliability-adaptive per-cascade CG floors on S4-S6 (default)",
    )
    group.add_argument(
        "--fixed-floor", dest="floor_format", action="store_const", const=FLOOR_FORMAT,
        help="Use the configured fixed floor on triggered windows",
    )
    if scratch:
        group.add_argument(
            "--no-floor", dest="floor_format", action="store_const", const=FORMAT,
            help="Reproduce the original scratch ladder with encoding weighting alone at S4",
        )
    p.set_defaults(floor_format=ADAPTIVE_FORMAT)


def configure(epochs=None, x_slices=None, fp32=False, clean=False, *, floor_format=ADAPTIVE_FORMAT):
    recipe = json.loads(RECIPE.read_text())
    cfg = read_config("full")
    t = cfg["training"]
    t.update(
        epochs=recipe["epochs"] if epochs is None else epochs,
        residual_weight=recipe["residual_weight"],
        matching_weight=recipe["matching_weight"],
        measurement_noise=[0.0] if clean else recipe["measurement_noise"],
        freeze_backbone=False,
    )
    cfg["data"].update(
        open_time=True,
        acquisition_context=True,
        x_slices=recipe["x_slices"] if x_slices is None else x_slices,
    )
    if min(t["epochs"], cfg["data"]["x_slices"]) < 1:
        raise ValueError("Positive epoch count and readout width required")
    # The common trainer uses the third flag to enable CUT and pass the full training target.
    cfg["experiments"].update({name: [False, False, name != "S0"] for name in STAGES})
    design = settings()
    if design["seed"] != cfg["seed"]:
        raise ValueError("Inconsistent model and sampling seeds")
    if floor_format not in (ADAPTIVE_FORMAT, FLOOR_FORMAT, FORMAT):
        raise ValueError("Unknown CG floor policy")
    cfg["model"].update(
        format=floor_format,
        design=design,
        limits=recipe["limits"],
        differential=recipe["differential"],
        transport=recipe["transport"],
    )
    if floor_format != FORMAT:
        cfg["model"]["lambda_floor"] = recipe["lambda_floor"]
    cfg["model"]["amp_bf16"] &= not fp32
    return cfg


def build(cfg, name, device, initialize=True):
    """Only the common trainer may restore a same-run snapshot after construction."""
    spec = dict(cfg["model"], stage=name)
    # S0-S3 have no measurement reliability probe. Keep their historical model specifications.
    if name in ("S0", "S1", "S2", "S3"):
        spec["format"] = FORMAT
        spec.pop("lambda_floor", None)
    spec["amp_bf16"] &= device.type == "cuda" and torch.cuda.is_bf16_supported()
    net = ConditionFlow(spec).to(device)
    if net.anchors is not None or not all(p.requires_grad for p in net.parameters()):
        raise ValueError("Scratch models may not depend on frozen parameters")
    return net, spec, sum(p.numel() for p in net.parameters())


def perturb(batch, fraction, seed):
    """Match the same noise realization, measurement norm and target scaling across arms."""
    if not fraction:
        return batch
    y, m, c, r = batch["inputs"]
    gen = torch.Generator(device=y.device).manual_seed(seed)
    eta = m * torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=gen)
    yn = y + eta * (fraction * y.norm() / eta.norm().clamp_min(1e-12))
    factor = yn.norm() / y.norm().clamp_min(1e-12)
    new = dict(
        batch,
        inputs=(yn / factor, m, c, r),
        scale=batch["scale"] * factor,
        target=batch["target"] / factor,
    )
    if "full" in batch:
        new["full"] = batch["full"] / factor
    return new


class Reader(FullReader):
    def __init__(self, cfg, device, metadata, world=1, rank=0):
        super().__init__(cfg, device, world, rank)
        self.metadata = metadata

    def train_batches(self, group, seed, epoch, skip, use_cut):
        for key, b in super().train_batches(group, seed, epoch, skip, use_cut):
            geom, spacing, organ = self.metadata[key]
            b["geometry"] = geom
            b["descriptor"] = dict(
                mask=b.pop("acquired_mask"),
                ts=b.pop("times"),
                anatomy=organ,
                family=b["method"],
                spacing_xyz_mm=spacing,
            )
            yield key, b


def loss_step(net, batch, criterion, t, epoch, step, use_cut, *, diagnostics=None, update=None):
    levels = t["measurement_noise"]
    # Rotate among the fixed levels to avoid always perturbing the same window positions.
    dose = levels[(step + epoch - 1 + step // 8) % len(levels)]
    b = perturb(batch, dose, 78010000 + step)
    device = b["target"].device
    # Per-update randomness makes metadata dropout and FM identical after a resume.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(39010000 + step)
        if device.type == "cuda":
            torch.cuda.manual_seed(39010000 + step)
        images, aux = net.training_path(
            *b["inputs"],
            b["venc"],
            **b["geometry"],
            descriptor=b["descriptor"],
            step=step,
            seed=61000000 + step,
        )
    total, parts = objective(images, b, criterion, t, epoch, step if update is None else update, use_cut)
    if "f3" in aux:
        ids, w, prior, delta = aux["f3"]
        target = flat(b["full"])[ids] - prior
        error, _, _ = residual_loss(target, delta, w, net.design)
        total = total + t["residual_weight"] * error
    if "path" in aux:
        gen = torch.Generator(device=device).manual_seed(62000000 + step)
        s = torch.rand((len(b["target"]),), device=device, generator=gen)
        transport_loss = net.transport.matching_loss(aux["path"], b["target"], s)
        total = total + t["matching_weight"] * transport_loss
    if diagnostics is not None:
        diagnostics.update(noise=dose, **aux["measurements"])
        if "path" in aux:
            diagnostics["matching"] = transport_loss.detach()
        if "f3" in aux:
            diagnostics["f3"] = error.detach()
    elif step == 0 or (step + 1) % t["log_every"] == 0:
        print(f"step={step + 1} noise={dose} acquisition={aux['measurements']}", flush=True)
    return total, parts


def main():
    os.umask(0o077)
    p = parser(__doc__, variants=False)
    p.allow_abbrev = False
    p.set_defaults(name="condition_scratch")
    add_floor_options(p, scratch=True)
    p.add_argument("--only", nargs="+", choices=list(STAGES), default=DEFAULTS)
    p.add_argument("--epochs", type=int)
    p.add_argument("--x-slices", type=int)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--clean", action="store_true", help="No added measurement noise in any arm")
    p.add_argument(
        "--resume", action="store_true", help="Continue only the selected stage of this same run"
    )
    p.add_argument("--check-inputs", action="store_true", help="Check Train paths and geometry, then exit")
    p.add_argument(
        "--pause-step", type=int, help="Save and stop a single selected arm at this absolute step"
    )
    args = p.parse_args()
    if len(set(args.only)) != len(args.only):
        p.error("Duplicate stages")
    if (args.resume or args.pause_step is not None) and len(args.only) != 1:
        p.error("For resume or pause select one stage with --only")
    if args.check_inputs and (args.plan or args.resume):
        p.error("Run --check-inputs separately")
    cfg = configure(args.epochs, args.x_slices, args.fp32, args.clean, floor_format=args.floor_format)
    cases, train, root = load_dataset(args, cfg)
    updates = full_budget(cfg, [("train", case) for case in train])
    if WORLD > 1:
        # As in f_joint.py: one update averages the gradient of WORLD windows, one per GPU.
        if args.plan or args.check_inputs or len(args.only) != 1:
            p.error("Multi-GPU training runs one stage (--only); run --plan and --check-inputs as a single process")
        updates = -(-len(train) // WORLD) * cfg["data"]["samples_per_case"]
    total = cfg["training"]["epochs"] * updates
    if args.pause_step is not None and not 1 <= args.pause_step <= total:
        p.error("--pause-step must fall inside the training budget")
    held = {tuple(c["case_id"].split("_")[:2]) for c in cases if c["dataset_group"] != "train"}
    overlap = sum(tuple(c["case_id"].split("_")[:2]) in held for c in train)
    shared = f" on {WORLD} GPUs ({WORLD} windows per update)" if WORLD > 1 else ""
    if RANK == 0:
        print(
            f"SCRATCH | {len(train)} original Train scans, {overlap} overlapping subject proxies | "
            f"{updates} steps/epoch, {total} updates per arm{shared} | {root}"
        )
        print(
            "Independent initialization, shared sampling and curriculum. No teacher. Noise fractions:",
            cfg["training"]["measurement_noise"],
        )
    for name in args.only if RANK == 0 else ():
        torch.manual_seed(cfg["seed"])
        model, _, count = build(cfg, name, torch.device("cpu"))
        policy = "adaptive" if model.adaptive else "fixed" if any(model.lambda_floor) else "none"
        print(f"{name} {STAGES[name]} | {count:,} trainable | floor_policy={policy}")
        del model
    if args.plan:
        return
    check_sources(train)
    metadata = {}
    for case in train:
        geom = scan_meta(case)
        params = read_params(case["files"]["params.csv"])
        key = case["case_id"]
        metadata[key] = (geom, list(map(float, params["resolution"].split(";"))), key.split("_")[-1])
    if args.check_inputs:
        print("Train source and geometry checks passed", len(metadata))
        return
    if WORLD > 1:
        device = torch.device("cuda", LOCAL_RANK)
        distributed.initialize(WORLD, RANK, LOCAL_RANK)
    else:
        device = compute_device(args.device)
    spec = provenance(cfg, args)
    if WORLD > 1:
        spec["world"] = WORLD  # the update budget depends on it; a resume with another GPU count is refused
    sources = [
        Path(__file__).parent / n
        for n in (
            "train_scratch.py",
            "floor_policy.py",
            "condition_adapter.py",
            "condition_flow.py",
            "phase_matching.py",
            "f_full.py",
            "head.py",
            "f_heads.py",
        )
    ]
    sources.extend(
        [
            RECIPE,
            ROOT / "experiments/temporal/observations.py",
            ROOT / "scripts/temporal_full.py",
            ROOT / "scripts/train_condition_scratch.sh",
        ]
    )
    spec.update(
        initialization="scratch", scratch_sources={str(s.relative_to(ROOT)): sha256(s) for s in sources}
    )
    for name in args.only:
        if (root / name / "last.pt").exists() != args.resume:
            p.error(f"Use a new --name or explicitly --resume --only {name} for its existing checkpoint")
    if RANK == 0:
        sig = freeze(root, spec)
    if WORLD > 1:
        torch.distributed.barrier()  # run.json is written (or verified) by rank 0 before the others read it
        if RANK:
            if json.loads((root / "run.json").read_text()) != json.loads(json.dumps(spec)):
                raise RuntimeError("Ranks disagree on code, config, cohort or inputs")
            sig = {"run": sha256(root / "run.json")}
    for name in args.only:
        path = GUARD.directory(root / name)
        # Under torchrun rank 0 owns the run directory: it alone holds the lock and writes files.
        with locked(path) if RANK == 0 else nullcontext():
            if (path / "last.pt").exists() != args.resume:
                raise RuntimeError("Checkpoint changed while acquiring lock")
            run(
                root,
                cfg,
                {"train": train},
                name,
                device,
                Reader(cfg, device, metadata, WORLD, RANK),
                sig,
                pause_step=args.pause_step,
                factory=build,
                loss_step=loss_step,
                world=WORLD,
                rank=RANK,
            )


if __name__ == "__main__":
    main()
