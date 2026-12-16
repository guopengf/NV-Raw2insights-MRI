"""Fixed cohort and acquisition plans, shared by all temporal variants."""

import json
from collections import Counter
from pathlib import Path

from cohort import reduced_cohort, subject_id
from train_ablation import prepare
from windows import GUARD, estimate
from workflow import load_dataset, provenance, read_config, check_sources

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "configs/temporal"


def setup(args):
    cfg = read_config(args.profile)
    design = json.loads(args.config.read_text())
    cfg["data"].update(
        open_time=True, dev_rates=design["dev_rates"], dev_method="gaussian"
    )
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.x_slices is not None:
        cfg["data"]["x_slices"] = args.x_slices
    if min(cfg["training"]["epochs"], cfg["data"]["x_slices"]) < 1:
        raise ValueError("Positive budget required")
    if not args.scratch:
        cfg["training"].update(design["finetune"])
    cfg["model"]["amp_bf16"] &= not args.fp32
    cases, train, root = load_dataset(args, cfg)
    if args.profile == "full":
        pairs = [("train", c) for c in train]
    else:
        pairs, roles = reduced_cohort(cfg, cases)
        pairs = [(r, c) for r, c in pairs if roles[c["case_id"]] != "monitor"]
        keys = {
            r: {subject_id(c["case_id"]) for tag, c in pairs if tag == r}
            for r in ("train", "dev")
        }
        held = {
            subject_id(c["case_id"]) for c in cases if c["dataset_group"] != "train"
        }
        if keys["train"] & keys["dev"] or (keys["train"] | keys["dev"]) & held:
            raise ValueError("Overlap in subject proxies")
    if set(cfg["experiments"]).intersection(design["variants"]):
        raise ValueError("Temporal variant names may not shadow the original controls")
    cfg["temporal"] = design
    cfg["experiments"].update(
        {n: [False, False, v["cut"]] for n, v in design["variants"].items()}
    )
    print(
        "Temporal",
        root,
        Counter(r for r, c in pairs),
        "seed",
        cfg["seed"],
        "epochs",
        cfg["training"]["epochs"],
    )
    return cfg, cases, root, pairs


def cache_spec(cfg, args, pairs):
    # Only data-dependent inputs govern the cache. Training has a separate signature.
    from copy import deepcopy

    c = {
        k: deepcopy(cfg[k]) for k in ("seed", "data", "online_undersampling", "profile")
    }
    c["training"] = {"epochs": cfg["training"]["epochs"]}
    prov = provenance(c, args)
    prov["files"] = {
        n: v
        for n, v in prov["files"].items()
        if n.endswith(
            (
                "/cache.py",
                "/data.py",
                "/windows.py",
                "/manifest.py",
                "/online_sampling.py",
            )
        )
    }
    return dict(
        **prov,
        roles={case["case_id"]: role for role, case in pairs},
        estimated_bytes=estimate(cfg, pairs),
    )


def windows_for(cfg, args, root, pairs):
    check_sources([c for _, c in pairs])
    if cfg["profile"] == "full":
        return {"train": [c for _, c in pairs]}
    spec = cache_spec(cfg, args, pairs)
    folder = GUARD.directory(root / "paired")
    dest = folder / "cache_spec.json"
    if dest.exists() and json.loads(dest.read_text()) != spec:
        raise ValueError("Cache signature changed. Choose a new run name.")
    return prepare(cfg, folder, pairs, spec["roles"], spec, args.workers)
