"""Train Condition and phase transport on a fixed epoch-40 B8F+F3 with two or four GPUs, fixed global batch of four.

Run scripts/train_condition_ddp.sh --checkpoint FILE --plan before training.
Reliability-adaptive floors are the default. Use --fixed-floor for the fixed control.
--epochs 10 --budget-hours 48 keeps one complete epoch if ten would exceed the budget.
The budget is a projection at epoch boundaries, not a timeout inside an epoch.
"""

import json
import math
import os
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from condition_flow import ConditionFlow, FLOOR_FORMAT, ADAPTIVE_FORMAT
from ddp_data import WORLD_SIZE, WINDOWS, lanes_for_rank, plans, to_batch
from f_full import scan_meta
from model import ROOT, criterion_for
from train_scratch import add_floor_options, configure, loss_step, RECIPE
from trainer import locked
from windows import GUARD, atomic_save, read_params, sha256
from workflow import check_sources, freeze, load_dataset, parser, provenance

SETTINGS = ROOT / "configs/temporal/condition_ddp.json"
PREFIXES = ("base.", "head.")


def configuration(epochs, budget_hours, *, adaptive=True, world=4):
    if world not in (2, 4):
        raise ValueError("Expected two or four GPUs")
    recipe = json.loads(SETTINGS.read_text())
    cfg = configure(
        recipe["epochs"] if epochs is None else epochs,
        floor_format=ADAPTIVE_FORMAT if adaptive else FLOOR_FORMAT,
    )
    if budget_hours is not None and (not math.isfinite(budget_hours) or budget_hours <= 0):
        raise ValueError("Expected a positive training budget")
    cfg["data"].update(
        {k: recipe[k] for k in ("case_cache_mib", "packed_read_limit_mib", "prefetch", "workers_per_lane")}
    )
    if cfg["data"]["samples_per_case"] != WINDOWS:
        raise ValueError("Unsupported window count")
    cfg["model"].update(lambda_floor=recipe["lambda_floor"], stage="S6")
    cfg["training"].update(
        freeze_backbone=True,
        lr=recipe["lr"],
        snapshot_updates=recipe["snapshot_updates"],
        world_size=world,
        accumulation=WORLD_SIZE // world,
        effective_batch=WORLD_SIZE,
        budget_hours=budget_hours,
        vel_warmup_start=1,
        vel_warmup_epochs=1,
        ang_warmup_start=1,
        ang_warmup_epochs=1,
    )
    return cfg


def verify_frozen(net, reference):
    state = net.state_dict()
    if not all(torch.equal(state[k].detach().cpu(), v) for k, v in reference.items()):
        raise RuntimeError("Frozen tensors changed")


def initialize(cfg, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (
        ck["experiment"] != "B8F_F3"
        or ck["epoch"] != 40
        or ck["model_config"]["cg_steps"] != cfg["model"]["cg_steps"]
    ):
        raise ValueError("Expected the original epoch 40 B8F_F3 snapshot")
    net = ConditionFlow(cfg["model"])
    state = net.state_dict()
    fixed = ck["model"]
    if fixed.keys() != {k for k in state if k.startswith(PREFIXES)}:
        raise ValueError("Incomplete B8F+F3 or unexpected trainable tensors")
    for k, v in fixed.items():
        if v.shape != state[k].shape or v.dtype != state[k].dtype or not torch.isfinite(v).all():
            raise ValueError(f"Incompatible or non-finite tensor {k}")
    state.update(fixed)
    net.load_state_dict(state, strict=True)
    net.train()
    net.base.eval().requires_grad_(False)
    net.head.eval().requires_grad_(False)
    if net.anchors is not None or any(
        p.requires_grad != k.startswith(("film.", "transport.")) for k, p in net.named_parameters()
    ):
        raise RuntimeError("Only Condition and phase transport may train")
    verify_frozen(net, fixed)
    return net, fixed


class TrainingLoss(torch.nn.Module):
    """Enter through DDP.forward, retaining gradients through the frozen final CG and F3."""

    def __init__(self, net, training):
        super().__init__()
        self.net = net
        self.training_config = training
        self.criterion = criterion_for(training)

    def forward(self, batch, epoch, window, update):
        d = {}
        loss, _ = loss_step(
            self.net,
            batch,
            self.criterion,
            self.training_config,
            epoch,
            window,
            True,
            diagnostics=d,
            update=update,
        )
        return loss, d


def signature(cfg, args, root, sha):
    record = provenance(cfg, args)
    sources = [
        SETTINGS,
        RECIPE,
        ROOT / "scripts/train_condition_ddp.sh",
        ROOT / "experiments/temporal/observations.py",
    ]
    sources.extend(
        Path(__file__).resolve().parent / f
        for f in (
            "condition_adapter.py",
            "floor_policy.py",
            "condition_flow.py",
            "phase_matching.py",
            "f_full.py",
            "f_heads.py",
            "head.py",
            "train_scratch.py",
            "ddp_data.py",
            "train_condition_ddp.py",
        )
    )
    record["files"].update({str(p.relative_to(ROOT)): sha256(p) for p in sources})
    record.update(initialization="frozen_B8F_F3_epoch40", checkpoint_sha256=sha)
    return freeze(root, record)


def should_finish(epoch, epochs, elapsed, budget):
    return epoch >= epochs or (budget is not None and elapsed * epochs / epoch > 3600 * budget)


def run(args, root, train, cfg, net, fixed, device, sha):
    rank = dist.get_rank()
    t = cfg["training"]
    steps = len(train) * WINDOWS // WORLD_SIZE
    total = steps * t["epochs"]
    path = root / "S6"
    shared = [None]
    if rank == 0:
        shared[0] = signature(cfg, args, root, sha)
    dist.broadcast_object_list(shared, src=0)
    header = dict(signature=shared[0], model_config=net.spec, experiment="S6", source_sha256=sha)
    last = path / "last.pt"
    if last.exists() != args.resume or (path / "done.json").exists():
        raise ValueError("Use a fresh --name or --resume for an unfinished run")
    net.to(device)
    trainable = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"], eta_min=t["eta_min"])
    step, prior, triggered = 0, 0.0, 0
    if args.resume:
        data = torch.load(last, map_location="cpu", weights_only=True)
        if any(data[k] != v for k, v in header.items()):
            raise ValueError("Resume signature mismatch")
        net.load_state_dict(data["model"], strict=True)
        verify_frozen(net, fixed)
        opt.load_state_dict(data["optimizer"])
        sched.load_state_dict(data["scheduler"])
        step, prior, triggered = data["step"], data["elapsed"], data["triggered"]
        if not 0 <= step <= total or data["epoch"] != step // steps:
            raise ValueError("Invalid resume position")
        del data
    ddp = DistributedDataParallel(TrainingLoss(net, t).to(device), device_ids=[rank], broadcast_buffers=False)
    init = time.monotonic()
    if rank == 0:
        print(f"DDP ready, step={step} frozen={len(fixed)} SHA256={sha}", flush=True)
    # All ranks see identical acquisition geometry. Never broadcast the underlying images.
    geometry = []
    for c in train:
        params = read_params(c["files"]["params.csv"])
        geometry.append(
            (scan_meta(c), list(map(float, params["resolution"].split(";"))), c["case_id"].split("_")[-1])
        )

    def save(elapsed):
        value = dict(
            **header,
            model=net.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            epoch=step // steps,
            step=step,
            elapsed=elapsed,
            triggered=triggered,
        )
        atomic_save(value, last)
        if step % steps == 0:
            atomic_save(value, path / f"epoch_{step // steps:02d}.pt")

    # Broadcast rank 0's budget decision, including a resume immediately after a boundary.
    def finished(elapsed):
        count = step // steps
        flag = [
            bool(
                count and step % steps == 0 and should_finish(count, t["epochs"], elapsed, t["budget_hours"])
            )
            if rank == 0
            else None
        ]
        dist.broadcast_object_list(flag, src=0)
        if rank == 0 and flag[0]:
            reason = "complete" if step == total else "budget_projection"
            info = dict(
                signature=header["signature"],
                state="done",
                reason=reason,
                step=step,
                epoch=count,
                elapsed=elapsed,
                triggered=triggered,
                windows=step * WORLD_SIZE,
                time=time.time(),
            )
            GUARD.json(path / "done.json", info)
            GUARD.json(path / "status.json", info)
            print(json.dumps(info), flush=True)
        return flag[0]

    if finished(prior):
        return
    for epoch in range(step // steps + 1, t["epochs"] + 1):
        stream = lanes_for_rank(cfg, train, epoch, rank, step % steps, geometry)
        tick = time.monotonic()
        for items in stream:
            wait = time.monotonic() - tick
            opt.zero_grad(set_to_none=True)
            micro = []
            if len(items) != t["accumulation"]:
                raise RuntimeError("Incomplete effective batch")
            for j, item in enumerate(items):
                _, _, logical, batch = to_batch(item, device)
                with ddp.no_sync() if j + 1 < len(items) else nullcontext():
                    loss, d = ddp(batch, epoch, (epoch - 1) * len(train) * WINDOWS + logical, step)
                    (loss / len(items)).backward()
                stats = torch.stack([loss.detach(), d["matching"], d["f3"]])
                micro.append(
                    torch.cat(
                        [
                            stats,
                            stats.new_tensor(
                                [
                                    d["trigger"],
                                    d["rho"],
                                    d["rho_diff"],
                                    wait,
                                    torch.cuda.max_memory_allocated() / 2**30,
                                    d.get("q", 0.0),
                                    d.get("floor_first", 0.0),
                                    d.get("floor_last", 0.0),
                                    logical,
                                    d["noise"],
                                ]
                            ),
                        ]
                    )
                )
                del batch, loss, d, stats
            if step == 0 and any(p.grad is None for p in trainable):
                raise RuntimeError("Missing adapter or transport gradients")
            grad = torch.nn.utils.clip_grad_norm_(trainable, t["clip_grad_norm"], error_if_nonfinite=True)
            local = torch.stack(micro)
            local = torch.cat(
                [local[:, :3], grad.detach().expand(len(micro), 1), local[:, 3:]], 1
            ).contiguous()
            rows = local.new_empty((WORLD_SIZE, local.size(1)))
            dist.all_gather_into_tensor(rows.view(-1), local.view(-1))
            values = rows.cpu()
            if len(set(values[:, 12].tolist())) != WORLD_SIZE:
                raise RuntimeError("Repeated logical window")
            if not torch.isfinite(values).all():
                raise FloatingPointError("Non-finite DDP training step")
            opt.step()
            step += 1
            triggered += int(values[:, 4].sum())
            if rank == 0:
                elapsed = prior + time.monotonic() - init
                speed = elapsed / step
                info = dict(
                    state="training",
                    epoch=epoch,
                    step=step,
                    steps_per_epoch=steps,
                    total=total,
                    windows=step * WORLD_SIZE,
                    elapsed=round(elapsed, 3),
                    seconds_per_step=round(speed, 3),
                    epoch_remaining_h=round(speed * (epoch * steps - step) / 3600, 3),
                    projected_total_h=round(speed * total / 3600, 3),
                    triggered=triggered,
                    loss=round(float(values[:, 0].mean()), 7),
                    matching=round(float(values[:, 1].mean()), 7),
                    f3=round(float(values[:, 2].mean()), 7),
                    grad=round(float(values[:, 3].mean()), 7),
                    max_wait_s=round(float(values[:, 7].max()), 3),
                    peak_GiB=round(float(values[:, 8].max()), 3),
                    active_windows=int(values[:, 4].sum()),
                    q=values[:, 9].tolist(),
                    first_floor=values[:, 10].tolist(),
                    last_floor=values[:, 11].tolist(),
                    logical=values[:, 12].int().tolist(),
                    noise=values[:, 13].tolist(),
                    time=time.time(),
                )
                if step in (1, 4) or step % t["snapshot_updates"] == 0 and step % steps:
                    save(elapsed)
                GUARD.json(path / "status.json", info)
                print(json.dumps(info), flush=True)
            del items, item, local, rows, micro
            tick = time.monotonic()
        if step != epoch * steps:
            raise RuntimeError("Incomplete rank schedule")
        sched.step()
        verify_frozen(net, fixed)
        elapsed = prior + time.monotonic() - init
        if rank == 0:
            save(elapsed)
        if finished(elapsed):
            return


def main():
    os.umask(0o077)
    p = parser(__doc__, variants=False)
    p.allow_abbrev = False
    p.set_defaults(name="condition_e40")
    p.add_argument("--checkpoint", type=Path, default=os.getenv("FLOW_E40"))
    p.add_argument("--epochs", type=int)
    add_floor_options(p)
    p.add_argument("--gpus", type=int, choices=[2, 4], default=4)
    p.add_argument("--budget-hours", type=float)
    p.add_argument("--memory-gib", type=float, help="Optional PyTorch per-rank allocation limit")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-inputs", action="store_true")
    args = p.parse_args()
    if not args.checkpoint or not args.checkpoint.is_file():
        p.error("Provide --checkpoint or set FLOW_E40")
    cfg = configuration(
        args.epochs, args.budget_hours, adaptive=args.floor_format == ADAPTIVE_FORMAT, world=args.gpus
    )
    _, train, root = load_dataset(args, cfg)
    plans(train, 1, cfg["seed"])
    rank = int(os.getenv("LOCAL_RANK", 0))
    torch.manual_seed(cfg["seed"])
    sha = sha256(args.checkpoint)
    net, fixed = initialize(cfg, args.checkpoint)
    if rank == 0:
        counts = {k: sum(p.numel() for p in module.parameters()) for k, module in net.named_children()}
        print(
            f"Train={len(train)} per_epoch={len(train) * WINDOWS // WORLD_SIZE} updates x {args.gpus} ranks x {WORLD_SIZE // args.gpus} accumulation adaptive={net.adaptive} "
            f"epochs={cfg['training']['epochs']} base_floor={net.lambda_floor} parameters={counts}",
            flush=True,
        )
    if args.plan:
        return
    if rank == 0:
        check_sources(train)
    if args.check_inputs:
        for c in train:
            scan_meta(c)
        print("Train inputs validated", len(train))
        return
    if int(os.environ.get("WORLD_SIZE", 0)) != args.gpus or int(os.environ["RANK"]) != rank:
        p.error("Run on one node through scripts/train_condition_ddp.sh")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if cfg["model"]["amp_bf16"] and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 capability required")
    if args.memory_gib is not None:
        free, size = torch.cuda.mem_get_info(device)
        cap = int(args.memory_gib * 2**30)
        if cap <= 0 or cap + 2**30 > free:
            raise RuntimeError(f"Insufficient free memory on rank {rank}")
        torch.cuda.set_per_process_memory_fraction(cap / size, device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
    try:
        with locked(GUARD.directory(root / "S6")) if rank == 0 else nullcontext():
            run(args, root, train, cfg, net, fixed, device, sha)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
