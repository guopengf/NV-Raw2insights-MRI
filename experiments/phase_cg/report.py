"""Paired internal-development reporting. Never rank using training loss."""

import csv
import json
from statistics import fmean

from windows import GUARD
from cohort import subject_id

METRICS = ("ang_deg", "relerr", "nrmse")


def write_csv(path, rows):
    if not rows:
        return
    tmp = GUARD.check(path.with_suffix(".part"))
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(GUARD.check(path))


def aggregate(rows):
    rates = sorted(set(int(r["R"]) for r in rows))
    summary = {}
    for suffix, group in [("", rows), ("_high", [r for r in rows if r["R"] >= 30])]:
        for metric in METRICS:
            summary[metric + suffix] = fmean(r[metric] for r in group)
    for rate in rates:
        for metric in METRICS:
            summary[f"{metric}_R{rate}"] = fmean(
                r[metric] for r in rows if r["R"] == rate
            )
    return summary


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def report(root, cfg):
    ndev = cfg["role_counts"]["dev"]
    rows = []
    deltas = []
    for lo, rates in [
        (10, (30, 50)),
        (8, (50,)),
        (10, (10,)),
        (10, (30,)),
        (10, (50,)),
    ]:
        meta = dict(epochs=f"{lo}-10", rates="+".join(map(str, rates)))
        methods = {}
        for name in cfg["experiments"]:
            folder = root / name
            info = read(folder / "done.json")
            if not info:
                continue
            values = {}
            for epoch in range(lo, 11):
                for entry in read(folder / f"epoch_{epoch:02d}.json")["dev"]:
                    if entry["R"] not in rates:
                        continue
                    key = entry["id"], entry["window"], entry["R"], epoch
                    if key in values:
                        raise ValueError("Duplicate key")
                    values[key] = entry
            if len(values) != ndev * (11 - lo) * len(rates) or (
                methods and values.keys() != next(iter(methods.values())).keys()
            ):
                raise ValueError("Missing paired observations")
            methods[name] = values
            rows.append(
                dict(
                    **meta,
                    model=name,
                    parameters=info["parameters"],
                    cases=ndev,
                    **{
                        metric: fmean(x[metric] for x in values.values())
                        for metric in METRICS
                    },
                )
            )
        for a, b in [
            ("E0", "B0"),
            ("B0", "B5"),
            ("B5", "B8"),
            ("B8", "B8F"),
            ("E0", "B8F"),
            ("B5", "B8F"),
        ]:
            if a not in methods or b not in methods:
                continue
            for metric in METRICS:
                diffs = {}
                for k, v in methods[a].items():
                    diffs.setdefault(subject_id(k[0]), []).append(
                        v[metric] - methods[b][k][metric]
                    )
                d = [fmean(diffs_for_subject) for diffs_for_subject in diffs.values()]
                deltas.append(
                    dict(
                        **meta,
                        reference=a,
                        candidate=b,
                        metric=metric,
                        subjects=len(d),
                        subject_mean_error_reduction=fmean(d),
                        subject_wins=sum(x > 0 for x in d),
                    )
                )
    write_csv(root / "ranking.csv", rows)
    write_csv(root / "subject_effects.csv", deltas)
