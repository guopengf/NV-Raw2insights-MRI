"""Pretrained initialization, explicit resume, immutable same-budget selection."""

import json
from functools import partial
import torch
from model import metrics
from report import aggregate
from setup_run import windows_for, HERE
from trainer import run, locked, forward
from verification import check, reset
from workflow import compute_device, freeze, provenance
from windows import GUARD, sha256
from observations import Reader
from transfer import construct, options, restore


@torch.no_grad()
def validate(net, reader, group, role):
    net.eval()
    rows = []
    for key, path in group:
        win = reader.window(key, path, "dev")
        if [m["R"] for m in win["masks"]] != reader.cfg["data"]["dev_rates"]:
            raise ValueError("Unexpected dev rates")
        for j, m in enumerate(win["masks"]):
            b = reader.batch(key, win, j, None, False)
            pred = forward(net, b)[-1]
            rows.append(
                dict(id=key, R=int(m["R"]), window=path.stem, **metrics(pred, b))
            )
            del pred, b
    return rows


def dispatch(args, cfg, cases, root, pairs):
    scanning = args.action in {"infer", "probe", "test"}
    names = args.only or (
        ["continue"]
        if scanning or args.action == "baseline"
        else cfg["temporal"]["default"]
    )
    if len(names) != len(set(names)) or not set(names) <= set(
        cfg["temporal"]["variants"]
    ):
        raise ValueError(
            "Select distinct variants from " + str(list(cfg["temporal"]["variants"]))
        )
    if args.plan:
        if scanning:
            from evaluation import choose

            print("Selected", len(choose(args, pairs, cases)), "scan(s)")
        for name in names:
            print(name, construct(cfg, name, torch.device("cpu"), False)[2])
        return
    times = json.loads(args.timing.read_text()) if args.timing else {}
    if args.action == "audit":
        from audit import audit

        return audit(args, cfg, root, cases)
    device = compute_device(args.device)
    if scanning:
        from evaluation import evaluate_scans

        return evaluate_scans(args, cfg, cases, pairs, root, names, device, times)
    recovering = args.resume or args.action == "validate"
    if recovering and not (root / "run.json").is_file():
        raise ValueError("Missing frozen experiment, cannot restore")
    if (
        not args.scratch
        and not recovering
        and (not args.teacher or not args.teacher.is_file())
    ):
        raise ValueError("Set FLOW_TEACHER/--teacher or request --scratch explicitly")
    groups = windows_for(cfg, args, root, pairs)
    if args.action == "baseline":
        reader = Reader(cfg, root, pairs, options(cfg, "continue"), device, times)
        net, meta, count = construct(cfg, "continue", device, teacher=args.teacher)
        rows = validate(net, reader, groups["dev"], "dev")
        summary = aggregate(rows)
        record = dict(
            weights=sha256(args.teacher),
            parameters=count,
            model=meta,
            rows=rows,
            summary=summary,
            windows=sha256(root / "paired/windows.json"),
        )
        out = root / ("frozen_bf16.json" if meta["amp_bf16"] else "frozen_fp32.json")
        if (
            out.is_file()
            and json.loads(out.read_text())["weights"] != record["weights"]
        ):
            raise ValueError("Different frozen teacher, use another --name")
        GUARD.json(out, record)
        print("Frozen FlowMoDL", summary)
        return
    if args.action == "check":
        return check(args, cfg, root, pairs, groups, names, device, times)
    teacher = None if args.scratch or recovering else args.teacher
    digest = sha256(teacher) if teacher else None
    if recovering:
        digest = json.loads((root / "run.json").read_text())["teacher_sha256"]
        if (digest is None) != args.scratch:
            raise ValueError("Keep --scratch consistent with initial training")
    spec = provenance(cfg, args)
    spec.update(
        teacher_sha256=digest,
        roles={c["case_id"]: r for r, c in pairs},
        times_sha256=sha256(args.timing) if args.timing else None,
        temporal_files={
            p.name: sha256(p)
            for p in HERE.glob("*.py")
            if not p.name.startswith("test_")
        },
    )
    if args.profile != "full":
        spec["windows"] = sha256(root / "paired/windows.json")
    elif args.action == "validate":
        raise ValueError(
            "No dev split in full; evaluate a locked checkpoint separately"
        )
    sig = freeze(root, spec)
    for name in names:
        reader = Reader(cfg, root, pairs, options(cfg, name), device, times)
        path = GUARD.directory(root / name)
        with locked(path):
            reset(device)
            if args.action == "validate":
                weights = path / "best.pt"
                net, _ = restore(cfg, name, device, weights, sig)
                rows = validate(net, reader, groups["dev"], "dev")
                out = dict(weights=sha256(weights), rows=rows, summary=aggregate(rows))
                GUARD.json(path / "validate.json", out)
                print(name, out["summary"])
                del net
                continue
            if (path / "last.pt").exists() and not args.resume:
                raise ValueError(
                    f"{name} already has a last.pt. Use --resume or choose a fresh --name"
                )
            if args.resume and not (path / "last.pt").exists():
                raise ValueError("No resumable checkpoint for " + name)
            run(
                root,
                cfg,
                groups,
                name,
                device,
                reader,
                sig,
                pause_step=args.pause_step,
                factory=partial(construct, teacher=teacher),
                validate=validate,
            )
