"""Audit only the original Train metadata, never open held-out scans to learn strata."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean
import math
import numpy as np
from cohort import subject_id
from windows import GUARD, read_params, shape_for, stats
from report import write_csv

PROXIES = ("center", "scanner", "protocol_proxy", "resolution")


def describe(c, meta):
    center, _, anatomy, *_ = c["case_id"].split("_")
    n = shape_for(c)[1]
    length = "short" if n <= 10 else "long" if n >= 18 else "middle"
    return dict(
        anatomy=anatomy,
        nt=n,
        sequence=length,
        center=center,
        scanner=meta.get("system_model") or "unknown",
        field=meta.get("field_strength", ""),
        resolution=meta.get("resolution", ""),
        protocol_proxy="|".join(
            meta.get(s, "") for s in ("TR", "TE", "FA", "resolution")
        ),
        venc_order=meta["venc_order"],
    )


def read_train(cases, workers=4, check_size=False):
    def row(c):
        m = read_params(c["files"]["params.csv"])
        stale = (
            [key for key, v in stats(c).items() if v["bytes"] != v["manifest_bytes"]]
            if check_size
            else []
        )
        return c, m, describe(c, m), stale

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(row, (c for c in cases if c["dataset_group"] == "train")))


def reference(cases):
    data = read_train(cases)
    return {key: {row[key] for _, _, row, _ in data} for key in PROXIES}


def membership(detail, ref):
    result = {}
    for key in PROXIES:
        val = detail[key]
        known = all(s not in ("", "unknown") for s in val.split("|"))
        result[key + "_in_Train"] = (
            ("yes" if val in ref[key] else "no") if known else "unknown"
        )
    return result


def audit(args, cfg, root, cases):
    from observations import get_grid
    import json

    times = json.loads(args.timing.read_text()) if args.timing else {}
    inventory = read_train(cases, args.workers, True)
    counts = defaultdict(Counter)
    rr = []
    train_ids = {subject_id(c["case_id"]) for c, _, _, _ in inventory}
    held = [c for c in cases if c["dataset_group"] != "train"]
    common = train_ids.intersection(subject_id(c["case_id"]) for c in held)
    for c, m, detail, stale in inventory:
        for k in ("center", "scanner", "anatomy", "venc_order", "nt"):
            counts[k][str(detail[k])] += 1
        counts["length"][detail["anatomy"] + "_" + detail["sequence"]] += 1
        counts["fields"].update(m.keys())
        counts["empty"].update(k for k, v in m.items() if not v.strip())
        counts["manifest_bytes_changed"].update(stale)
        counts["stale_cases"][str(bool(stale))] += 1
        if m.get("RR"):
            val = float(m["RR"])
            if math.isfinite(val) and val > 0:
                rr.append(val)
        a = np.fromstring(m["resolution"], sep=";")
        fov = np.fromstring(m["FOV"], sep=";")
        shape = shape_for(c)
        ok = (
            len(a) == 3
            and len(fov) == 3
            and np.all(a > 0)
            and np.allclose(a * shape[-1:-4:-1], fov, rtol=0.02, atol=1.0)
        )
        counts["spacing_fov_xyz_consistent"][str(ok)] += 1
        counts["matrix_matches_manifest"][
            str(list(map(int, m["matrix_size"].split(";"))) == list(shape))
        ] += 1
        counts["anisotropic_VENC"][
            str(len(set(map(float, m["VENC"].split(";")))) > 1)
        ] += 1
        grid = get_grid(
            shape[1], "cpu", times, c["case_id"], cfg["temporal"]["settings"]["timing"]
        )
        counts["coordinates"][grid.unit + ("_closed" if grid.period else "_open")] += 1
    report = dict(
        train=len(inventory),
        split_counts=Counter(c["dataset_group"] for c in cases),
        rr_valid=len(rr),
        rr_range=[min(rr), max(rr)] if rr else [],
        shared_proxy_count=len(common),
        train_with_shared_proxy=sum(
            subject_id(c["case_id"]) in common for c, _, _, _ in inventory
        ),
        heldout_with_shared_proxy=sum(subject_id(c["case_id"]) in common for c in held),
        **counts,
    )
    path = GUARD.directory(root) / "train_audit.json"
    GUARD.json(path, report)
    print(path, json.dumps(report, ensure_ascii=False))


def summarize(rows, folder):
    """One row per scan per R. Report every stratum, including tiny groups; no selection."""
    table = defaultdict(list)
    for row in rows:
        strata = {
            k: row[k]
            for k in (
                "anatomy",
                "sequence",
                "center",
                "scanner",
                "field",
                "resolution",
                "protocol_proxy",
                "mask",
                "shared_train_proxy",
                "time_unit",
                *(k + "_in_Train" for k in PROXIES),
            )
        }
        strata["all"] = "all"
        strata["anatomy_sequence"] = row["anatomy"] + "_" + row["sequence"]
        for field, value in strata.items():
            table[row["R"], field, str(value)].append(row)
    metrics = (
        "RelErr",
        "AngErr",
        "SSIM",
        "nRMSE",
        "ComplexDiffErr",
        "peak_abs",
        "peak_frame_abs",
        "waveform_nrmse",
        "actual_R",
        "seconds",
        "frames_s",
    )
    out = []
    for (r, key, val), block in sorted(table.items()):
        if len({item["case"] for item in block}) != len(block):
            raise ValueError("Duplicate scan inside stratum")
        out.append(
            dict(
                R=r,
                by=key,
                value=val,
                n=len(block),
                **{k: fmean(x[k] for x in block) for k in metrics},
            )
        )
    write_csv(folder / "strata.csv", out)
