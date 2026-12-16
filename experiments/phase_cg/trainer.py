"""Shared objective, model factory, checkpointing and paired development evaluation."""

import fcntl
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from statistics import fmean

import numpy as np
import torch
from model import JointUnroll, criterion_for, metrics, objective
from report import METRICS, aggregate, write_csv
from velocity_cg import VelocityUnroll
from windows import GUARD, atomic_save, make_batch, read_window, sha256

from experiments.paper.common import distributed


@contextmanager
def locked(root):
    with GUARD.check(root / ".lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another session already owns {root}") from None
        yield


class CachedReader:
    """Consume only complete windows. Load the next on CPU while GPU processes this one."""

    def __init__(self, root, device, epochs):
        self.root, self.device, self.epochs = root, device, epochs
        self.checked = {}

    def load(self, pair, role):
        key, file = pair
        marker = file.parent / (key + ".json")
        if not marker.is_file():
            raise RuntimeError("Missing completed cache item " + key)
        stat = file.stat()
        stamp = stat.st_size, stat.st_mtime_ns
        if key not in self.checked:
            info = json.loads(marker.read_text())
            (entry,) = info["windows"]
            if (
                info["id"] != key
                or info["role"] != ("train" if role == "train" else "dev")
                or entry["file"] != file.name
                or sha256(file) != entry["sha256"]
            ):
                raise RuntimeError("Invalid cache record " + key)
            self.checked[key] = stamp
        elif stamp != self.checked[key]:
            raise RuntimeError("Frozen cache was replaced: " + key)
        win = read_window(file, torch.device("cpu"))
        if role == "train":
            if len(win["masks"]) != self.epochs:
                raise ValueError("Unexpected training masks")
        elif [r["R"] for r in win["masks"]] != [10, 30, 50]:
            raise ValueError("Unexpected dev masks")
        return win

    def windows(self, group, role):
        if not group:
            return
        with ThreadPoolExecutor(1) as loader:
            next_win = loader.submit(self.load, group[0], role)
            for i, (key, path) in enumerate(group):
                win = next_win.result()
                if i + 1 < len(group):
                    next_win = loader.submit(self.load, group[i + 1], role)
                for field in ("full", "coils", "roi", "venc"):
                    win[field] = win[field].to(self.device)
                yield key, path, win
                del win

    def train_batches(self, group, seed, epoch, skip, use_cut):
        train = list(group)
        random.Random(seed + epoch).shuffle(train)
        for key, _, win in self.windows(train[skip:], "train"):
            yield key, make_batch(win, epoch - 1, use_cut)


def make_net(cfg, name, device):
    model_cfg = dict(
        cfg["model"],
        amp_bf16=cfg["model"]["amp_bf16"]
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported(),
    )
    flags = cfg["experiments"][name]
    net = (
        VelocityUnroll(name, model_cfg)
        if isinstance(flags, str) and name == flags
        else JointUnroll(flags, model_cfg)
    )
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    if (
        count != cfg["parameters"][name]
        or len(net.base.cascades) != 8
        or net.steps != 30
        or not all(p.requires_grad for p in net.parameters())
    ):
        raise ValueError(f"Incomplete model {name} {count} parameters")
    return net.to(device), model_cfg, count


def forward(net, batch):
    extra = {"venc": batch["venc"]} if isinstance(net, VelocityUnroll) else {}
    preds = net(*batch["inputs"], **extra)
    if len(preds) != 8:
        raise ValueError("Incomplete cascade output")
    return preds


@torch.no_grad()
def evaluate(net, reader, group, role):
    net.eval()
    rows = []
    for key, path, win in reader.windows(group, role):
        for j in range(len(win["masks"])):
            batch = make_batch(win, j)
            pred = forward(net, batch)[-1]
            rows.append(
                dict(
                    id=key, window=path.stem, R=int(batch["R"]), **metrics(pred, batch)
                )
            )
            del pred, batch
        del win
    if len(rows) != 3 * len(group):
        raise RuntimeError("Incomplete evaluation")
    return rows


def supervised_step(net, batch, criterion, training, epoch, step, use_cut):
    return objective(forward(net, batch), batch, criterion, training, epoch, step, use_cut)


def run(root, cfg, groups, name, device, reader, sig, pause_step=None, *,
        factory=None, validate=evaluate, loss_step=supervised_step, world=1, rank=0):
    """world > 1 (torchrun): every rank holds the same weights and reads its own share of the cases; one update
    applies the gradient averaged over the ranks' windows. Rank 0 alone writes files. FLOW_DEADLINE (unix
    seconds) saves and returns at the next checkpoint once it has passed, so a time-limited job ends cleanly."""
    main = rank == 0
    deadline = float(os.getenv("FLOW_DEADLINE") or 0)
    if world > 1 and (groups.get("dev") or groups.get("monitor")):
        raise ValueError("Multi-GPU training covers the full Train run without dev or monitor groups")
    path = GUARD.directory(root / name)
    if (path / "done.json").exists():
        done = json.loads((path / "done.json").read_text())
        if done["signature"] != sig or not (path / "last.pt").is_file():
            raise ValueError("Stale completion record")
        print(f"{name} already completed", flush=True)
        return

    def status(state, **kwargs):
        if not main:
            return
        GUARD.json(
            path / "status.json",
            dict(
                state=state,
                name=name,
                pid=os.getpid(),
                gpu=os.getenv("FLOW_GPU"),
                time=time.time(),
                **kwargs,
            ),
        )

    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if factory is None:
        net, model_cfg, count = make_net(cfg, name, device)
    else:
        net, model_cfg, count = factory(cfg, name, device, initialize=not (path / "last.pt").exists())
    flags = cfg["experiments"][name]
    use_cut = isinstance(flags, str) or flags[2]
    t = cfg["training"]
    trainable = [p for p in net.parameters() if p.requires_grad]
    frozen_base = t.get("freeze_backbone", False)
    if frozen_base and (not trainable or any(p.requires_grad for p in net.base.parameters())):
        raise ValueError("Frozen training requires fixed FlowMoDL weights and trainable additions")
    groups_lr = trainable
    if factory is not None and "new_lr" in t:
        # A wrapped velocity solver includes new coefficients outside FlowMoDL.
        backbone = getattr(net, "backbone", net.base)
        base_ids = {id(p) for p in backbone.parameters()}
        base = [p for p in trainable if id(p) in base_ids]
        added = [p for p in trainable if id(p) not in base_ids]
        groups_lr = [dict(params=base)] if base else []
        if added:
            groups_lr.append(dict(params=added, lr=t["new_lr"]))
    opt = torch.optim.AdamW(
        groups_lr, lr=t["lr"], weight_decay=t["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=t["epochs"], eta_min=t["eta_min"]
    )
    criterion = criterion_for(t)
    initial = dict(
        experiment=name,
        flags=cfg["experiments"][name],
        model_config=model_cfg,
        signature=sig,
    )
    best, best_epoch = (float("inf"), float("inf")), 0
    last = path / "last.pt"
    start, step, partial, elapsed = 1, 0, [], 0.0
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if any(saved[k] != v for k, v in initial.items()):
            raise ValueError("Incompatible checkpoint")
        net.load_state_dict(saved["model"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        start = saved["epoch"] + 1
        step, partial, elapsed = saved["step"], saved["partial"], saved["elapsed"]
        best, best_epoch = saved["best"], saved["best_epoch"]
        del saved
    # Each rank reads ceil(cases / world) cases per epoch (the shared order is padded from its head).
    updates = -(-len(groups["train"]) // world) * cfg["data"].get("samples_per_case", 1)
    if step != (start - 1) * updates + len(partial) or not (
        0 <= len(partial) <= updates
    ):
        raise ValueError("Invalid optimizer position")
    if world > 1:
        distributed.all_ranks_equal([step, len(partial), *distributed.fingerprint(net)], "start point or weights")
    if main:
        print(
            f"{name} GPU={os.getenv('FLOW_GPU')} trainable={count:,} cascades=8 CG={net.steps} bf16={model_cfg['amp_bf16']} cut={use_cut} step={step}"
            + (f" ranks={world} updates/epoch={updates}" if world > 1 else ""), flush=True
        )
    status("loading", step=step)

    def save(completed, partial, elapsed, summary=None):
        if world > 1:
            distributed.all_ranks_equal(distributed.fingerprint(net), "weights")
        if not main:
            return
        atomic_save(
            dict(
                **initial,
                model=net.state_dict(),
                epoch=completed,
                step=step,
                partial=partial,
                elapsed=elapsed,
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                best=best,
                best_epoch=best_epoch,
                summary=summary,
            ),
            last,
        )

    def peak():
        return (
            torch.cuda.max_memory_allocated(device) / 2**30
            if device.type == "cuda"
            else 0
        )

    for epoch in range(start, t["epochs"] + 1):
        clock = time.monotonic() - elapsed
        net.train()
        if frozen_base:
            net.base.eval()
        lr = opt.param_groups[0]["lr"]
        losses = partial
        for key, batch in reader.train_batches(
            groups["train"], seed, epoch, len(losses), use_cut
        ):
            opt.zero_grad(set_to_none=True)
            loss, parts = loss_step(net, batch, criterion, t, epoch, step, use_cut)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {epoch} {step} {key}")
            loss.backward()
            distributed.sync_gradients(trainable, world)
            if world > 1:
                # Log and checkpoint the mean over the ranks' windows; every rank keeps the same list.
                loss = loss.detach().float()
                torch.distributed.all_reduce(loss)
                loss = loss / world
            norm = torch.nn.utils.clip_grad_norm_(
                trainable, t["clip_grad_norm"], error_if_nonfinite=True
            )
            if step == 0 and any(p.grad is None for p in trainable):
                raise RuntimeError(
                    "Inactive parameters: "
                    + str([k for k, p in net.named_parameters() if p.requires_grad and p.grad is None])
                )
            opt.step()
            step += 1
            losses.append(loss.item())
            i = len(losses)
            del loss, parts, batch
            if main and (i <= 3 or i % t["log_every"] == 0 or i == updates):
                seconds = time.monotonic() - clock
                print(
                    f"{name} epoch={epoch} {i}/{updates} step={step} loss={losses[-1]:.6f} grad_norm={norm.item():.5f} peak={peak():.3f} GiB elapsed={seconds:.1f}s",
                    flush=True,
                )
                status(
                    "training",
                    epoch=epoch,
                    step=step,
                    iteration=i,
                    loss=losses[-1],
                    peak_GiB=peak(),
                    elapsed=seconds,
                )
            if i % 25 == 0 or i == updates or step == pause_step or step == 1:
                save(epoch - 1, losses, time.monotonic() - clock)
                # Decided together at a checkpoint that was just written; an epoch end finishes its bookkeeping.
                late = bool(deadline) and time.time() > deadline and i != updates
                if world > 1:
                    late, = distributed.any_rank(late)
                if late:
                    if main:
                        print(f"{name} DEADLINE_STOP epoch={epoch} {i}/{updates} step={step}", flush=True)
                    return
            if step == pause_step:
                return
        if len(losses) != updates:
            raise RuntimeError(f"Incomplete epoch: {len(losses)} of {updates}")
        if factory is not None:
            train_seconds = time.monotonic() - clock
        sched.step()
        rows, summary = [], {}
        if groups.get("dev"):
            status("validating", epoch=epoch, step=step)
            rows = validate(net, reader, groups["dev"], "dev")
            summary = aggregate(rows)
        if not main:
            # Keep the collective weight check of the epoch-end save in step with rank 0.
            partial, elapsed = [], 0.0
            save(epoch, partial, elapsed)
            continue
        hist = dict(
            epoch=epoch,
            lr=lr,
            seconds=time.monotonic() - clock,
            peak_GiB=peak(),
            train_loss=fmean(losses),
            **summary,
        )
        if factory is not None:
            hist.update(train_seconds=train_seconds, windows_per_second=updates * world / train_seconds)
        gains = (
            None
            if getattr(net, "flow_gain", None) is None
            else (0.25 * torch.tanh(4 * net.flow_gain.detach())).tolist()
        )
        GUARD.json(
            path / f"epoch_{epoch:02d}.json",
            dict(row=hist, summary=summary, dev=rows, flow_gains=gains),
        )
        write_csv(
            path / "history.csv",
            [
                json.loads((path / f"epoch_{i:02d}.json").read_text())["row"]
                for i in range(1, epoch + 1)
            ],
        )
        score = (summary["ang_deg_high"], summary["relerr_high"]) if summary else None
        if score is not None and score < best:
            best, best_epoch = score, epoch
            atomic_save(
                dict(**initial, model=net.state_dict(), epoch=epoch, summary=summary),
                path / "best.pt",
            )
        partial, elapsed = [], 0.0
        save(epoch, partial, elapsed, summary)
        if score:
            print(
                f"{name} R>=30 angle={score[0]:.4f} RelErr={score[1]:.6f} peak={peak():.2f} GiB"
            )
        else:
            print(
                f"{name} epoch={epoch} train_loss={hist['train_loss']:.6f} peak={peak():.2f} GiB"
            )
            # Preserve a recoverable snapshot at each configured epoch, outside the source dataset.
            if epoch % t["snapshot_interval"] == 0 or epoch == t["epochs"]:
                atomic_save(
                    dict(**initial, model=net.state_dict(), epoch=epoch),
                    path / f"epoch_{epoch:02d}.pt",
                )
    if step != updates * t["epochs"]:
        raise ValueError("Incomplete updates")
    if not main:
        return
    if groups.get("monitor"):
        status("monitor", epoch=t["epochs"], step=step)
        monitor = validate(net, reader, groups["monitor"], "monitor")
        GUARD.json(
            path / "monitor_final.json",
            dict(
                excluded_from_selection=True, summary=aggregate(monitor), rows=monitor
            ),
        )
    GUARD.json(
        path / "done.json",
        dict(
            parameters=count,
            epoch=t["epochs"],
            steps=step,
            best_epoch=best_epoch or None,
            signature=sig,
        ),
    )
    status("complete", epoch=t["epochs"], step=step)


@torch.inference_mode()
def audit_attention(root, group, device):
    """Paired counterfactuals with the same trained weights, no additional training."""
    path = root / "B8F"
    meta = json.loads((path / "done.json").read_text())
    state = torch.load(
        GUARD.check(path / "last.pt"), map_location="cpu", weights_only=True
    )
    if state["experiment"] != "B8F" or state["epoch"] != meta["epoch"]:
        raise ValueError("Complete B8F training before the inference-only audit")
    net = VelocityUnroll("B8F", state["model_config"])
    net.load_state_dict(state["model"], strict=True)
    net.to(device).eval()
    rows = []
    for i, (_, file) in enumerate(sorted(group), 1):
        win = read_window(file, device)
        idx = next(j for j, mask in enumerate(win["masks"]) if mask["R"] == 50)
        batch = make_batch(win, idx)
        row = dict(case=i, R=50)
        for mode in ("aligned", "off", "shifted"):
            net.attention_mode = mode
            vals = metrics(forward(net, batch)[-1], batch)
            row.update({mode + "_" + key: float(val) for key, val in vals.items()})
            if mode != "aligned":
                row.update(
                    {
                        mode + "_minus_aligned_" + key: float(val)
                        - row["aligned_" + key]
                        for key, val in vals.items()
                    }
                )
        rows.append(row)
        del win, batch
    write_csv(root / "attention_R50.csv", rows)
    for mode in ("off", "shifted"):
        print(
            f"R50 {mode} - aligned (positive favors aligned):",
            {
                key: fmean(r[mode + "_minus_aligned_" + key] for r in rows)
                for key in METRICS
            },
        )
