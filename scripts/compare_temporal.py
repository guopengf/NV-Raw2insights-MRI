"""Paired reduced-Train comparisons. Never reads held-out files or selects hyperparameters."""

import argparse
import json
import os
from pathlib import Path
from statistics import fmean

from experiments.paper.common.safety import OutputGuard, sha256
from report import write_csv

METRICS = ("relerr", "ang_deg", "nrmse")


def read(path):
    return json.loads(path.read_text())


def paired(rows, ref):
    def align(data):
        by_key = {(r["id"], r["window"], int(r["R"])): r for r in data}
        if len(by_key) != len(data) or not data:
            raise ValueError("Missing or duplicate observations")
        return by_key

    x, y = align(rows), align(ref)
    if x.keys() != y.keys():
        raise ValueError("Unpaired scans, windows or rates")
    for rate in [None] + sorted({k[2] for k in x}):
        keys = [k for k in x if rate is None or k[2] == rate]
        scans = sorted({k[0] for k in keys})
        block = {"R": "all" if rate is None else str(rate), "scans": len(scans)}
        for metric in METRICS:

            def mean(data, key):
                return fmean(data[k][metric] for k in keys if k[0] == key)

            values = [mean(x, i) for i in scans]
            deltas = [a - mean(y, i) for a, i in zip(values, scans)]
            block[metric] = fmean(values)
            block[metric + "_delta"] = fmean(deltas)
            block[metric + "_better"] = sum(d < 0 for d in deltas)
        yield block


def improvements(data, recipe):
    """Positive reductions are relative to each matched control, per scan and R."""
    for label, control, candidate in recipe:
        if control not in data or candidate not in data:
            continue
        a, b = data[control], data[candidate]
        for row, baseline in zip(paired(b, a), paired(a, a), strict=True):
            result = dict(
                effect=label,
                control=control,
                candidate=candidate,
                R=row["R"],
                scans=row["scans"],
            )
            for key in METRICS:
                delta = -row[key + "_delta"]
                result[key + "_control"] = baseline[key]
                result[key + "_candidate"] = row[key]
                result[key + "_reduction"] = delta
                result[key + "_reduction_pct"] = (
                    100 * delta / baseline[key] if baseline[key] else None
                )
                result[key + "_better"] = row[key + "_better"]
            yield result


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=["quick", "scale"], default="quick")
    p.add_argument("--name", default="temporal_v1")
    p.add_argument("--output", type=Path, default=os.getenv("FLOW_OUTPUT", "outputs"))
    p.add_argument("--only", nargs="+", required=True)
    p.add_argument("--reference", default="velocity")
    p.add_argument(
        "--epoch", default="last", help="last, best, or a fixed positive epoch"
    )
    p.add_argument(
        "--effects",
        action="store_true",
        help="Also write matched module effects for selected variants",
    )
    args = p.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        p.error("Require a run name")
    guard = OutputGuard()
    root = guard.check(args.output / args.profile / args.name)
    guard.output_root = root
    spec = read(root / "run.json")
    run = {"run": sha256(root / "run.json")}
    cfg = spec["config"]
    allowed = set(cfg["temporal"]["variants"]) | {"frozen"}
    if not set(args.only + [args.reference]) <= allowed or len(set(args.only)) != len(
        args.only
    ):
        p.error("Unknown or duplicate variant")
    if args.epoch not in {"last", "best"} and not (
        args.epoch.isdigit() and int(args.epoch) > 0
    ):
        p.error("Invalid epoch")

    def load(name):
        if name == "frozen":
            file = (
                "frozen_bf16.json" if cfg["model"]["amp_bf16"] else "frozen_fp32.json"
            )
            saved = read(root / file)
            if (
                saved["weights"] != spec["teacher_sha256"]
                or saved["windows"] != spec["windows"]
            ):
                raise ValueError("Wrong initialization or development cohort")
            return saved["rows"], dict(
                epoch=0,
                parameters=saved["parameters"],
                train_s=0,
                total_s=0,
                windows_s=None,
                peak_gib=None,
            )
        folder = root / name
        done = read(folder / "done.json")
        if (
            done["signature"] != run
            or done["steps"] != cfg["training"]["epochs"] * cfg["role_counts"]["train"]
        ):
            raise ValueError("Different run or training budget")
        epoch = (
            done["epoch"]
            if args.epoch == "last"
            else done["best_epoch"]
            if args.epoch == "best"
            else int(args.epoch)
        )
        rows = read(folder / f"epoch_{epoch:02d}.json")["dev"]
        hist = [
            read(folder / f"epoch_{i:02d}.json")["row"]
            for i in range(1, done["epoch"] + 1)
        ]
        train = sum(h["train_seconds"] for h in hist)
        return rows, dict(
            epoch=epoch,
            parameters=done["parameters"],
            train_s=train,
            total_s=sum(h["seconds"] for h in hist),
            windows_s=done["steps"] / train,
            peak_gib=max(h["peak_GiB"] for h in hist),
        )

    ref, _ = load(args.reference)
    expected = {
        (k, r)
        for k, role in spec["roles"].items()
        if role == "dev"
        for r in cfg["data"]["dev_rates"]
    }
    if {(item["id"], item["R"]) for item in ref} != expected or len(ref) != len(
        expected
    ):
        raise ValueError("Incomplete development cohort")
    data = {args.reference: ref}
    out = []
    print("Paired dev only. Negative delta means lower error.")
    for name in args.only:
        values, meta = load(name)
        data[name] = values
        for row in paired(values, ref):
            if row["R"] == "all":
                print(
                    name,
                    meta["epoch"],
                    *(f"{k} {row[k]:.6f} ({row[k + '_delta']:+.6f})" for k in METRICS),
                )
            out.append(dict(model=name, reference=args.reference, **meta, **row))
    result = root / f"paired_{args.epoch}_vs_{args.reference}.csv"
    write_csv(guard.check(result), out)
    print(result)
    if args.effects:
        suite = read(
            Path(__file__).resolve().parents[1] / "configs/temporal/full_suite.json"
        )
        controls = list(improvements(data, suite["comparisons"]))
        if not controls:
            p.error("No matched comparisons in the selected variants")
        report = guard.check(root / f"effects_{args.epoch}.csv")
        write_csv(report, controls)
        print("Module effects. Positive reduction means lower error.", report)


if __name__ == "__main__":
    main()
