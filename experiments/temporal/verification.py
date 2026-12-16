"""Compare all eight complex iterates to the upstream path and time short GPU steps."""

import time
from statistics import median
import torch
from model import make_sense_ops, objective, criterion_for
from trainer import forward
from observations import Reader
from transfer import construct, options
from utils.sense import centered_fftn, centered_ifftn
from windows import GUARD, shape_for, sha256


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak(device):
    return (
        torch.cuda.max_memory_allocated(device) / 2**30
        if device.type == "cuda"
        else None
    )


def reset(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def check(args, cfg, root, pairs, groups, names, device, times):
    if args.scratch or not args.teacher or args.profile == "full":
        raise ValueError("Check uses a pretrained model and one reduced Train window")
    # A small native training slab, chosen without looking at the scores.
    by_id = {c["case_id"]: c for r, c in pairs}
    key, path = min(
        groups["train"],
        key=lambda pair: (
            shape_for(by_id[pair[0]])[2]
            * shape_for(by_id[pair[0]])[3]
            * shape_for(by_id[pair[0]])[4],
            pair[0],
        ),
    )

    def batch_for(name):
        reader = Reader(cfg, root, pairs, options(cfg, name), device, times)
        win = reader.window(key, path, "train")
        return reader.batch(key, win, 0, 0, True)

    b = batch_for("continue")
    y, mask, coils, rate = b["inputs"]
    # Include exactly the same centered readout round trip in both paths.
    raw = centered_fftn(y, (-1,))
    hybrid = centered_ifftn(raw, (-1,))
    original, meta, _ = construct(cfg, "continue", device, teacher=args.teacher)
    original.eval()
    with torch.no_grad():
        f, fh = make_sense_ops(coils, decouple_readout=True)
        expected = original.base(raw, mask, f, fh, usrate=rate, training=True)
        expected = [x.detach().cpu() for x in expected]
    assert len(expected) == 8
    report = dict(
        teacher_sha256=sha256(args.teacher),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        input_shape=list(y.shape),
        R=float(rate.item()),
        amp_bf16=meta["amp_bf16"],
        models={},
    )
    del f, fh, original, b, raw, y
    for name in names:
        torch.manual_seed(cfg["seed"])
        net, _, count = construct(cfg, name, device, teacher=args.teacher)
        net.eval()
        start = time.monotonic()
        b = batch_for(name)
        load_sec = time.monotonic() - start
        b["inputs"] = (hybrid, *b["inputs"][1:])
        with torch.no_grad():
            pred = forward(net, b)
            diffs = [float((a.cpu() - x).abs().max()) for a, x in zip(pred, expected)]
            for a, x in zip(pred, expected):
                torch.testing.assert_close(a.cpu(), x, rtol=0, atol=0)
            del pred
            reset(device)
            seconds = []
            for _ in range(3):
                sync(device)
                start = time.monotonic()
                forward(net, b)
                sync(device)
                seconds.append(time.monotonic() - start)
            infer_peak = peak(device)
        t = cfg["training"]
        opt = torch.optim.AdamW(net.parameters(), lr=t["lr"])
        crit = criterion_for(t)
        norm, losses, train_time = [], [], []
        net.train()
        reset(device)
        for j in range(3):
            sync(device)
            start = time.monotonic()
            opt.zero_grad(set_to_none=True)
            out = forward(net, b)
            loss, _ = objective(out, b, crit, t, 1, j, options(cfg, name)["cut"])
            if not torch.isfinite(loss):
                raise FloatingPointError(name)
            loss.backward()
            if any(p.grad is None for p in net.parameters()):
                raise RuntimeError("Disconnected weights")
            if j == 1:
                for k, p in net.named_parameters():
                    if k.startswith(
                        ("kernels.", "cycle.", "down.", "up.", "condition.")
                    ) and not (p.grad.abs().sum() > 0):
                        raise ValueError("No signal in " + k)
            norm.append(
                float(
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1.0, error_if_nonfinite=True
                    )
                )
            )
            opt.step()
            losses.append(float(loss.detach()))
            del out, loss
            sync(device)
            train_time.append(time.monotonic() - start)
        row = dict(
            parameters=count,
            max_abs_by_stage=diffs,
            train_peak_gib=peak(device),
            infer_peak_gib=infer_peak,
            train_s=median(train_time),
            infer_s=median(seconds),
            train_windows_s=1 / median(train_time),
            infer_windows_s=1 / median(seconds),
            losses=losses,
            grad_norm=norm,
            input_s=load_sec,
        )
        print(name, row, flush=True)
        report["models"][name] = row
        del net, b, opt, crit
    GUARD.json(
        root / ("check_bf16.json" if meta["amp_bf16"] else "check_fp32.json"), report
    )
