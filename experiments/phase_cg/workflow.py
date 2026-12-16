"""Input validation, run identity and entry points shared by full and reduced training."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import torch
from model import FLOW, ROOT, VENDOR
from trainer import locked
from full_data import h5_store
from windows import GUARD, INPUTS, sampler, sha256, shape_for

from experiments.paper.common.manifest import read_manifest

HERE = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"


def read_config(profile):
    if ROOT != HERE.parents[1]:
        raise ValueError("Unset MRI_REPO to use this standalone checkout")
    if profile not in ("full", "quick", "scale"):
        raise ValueError("Unknown training profile")
    cfg = json.loads((CONFIGS / "common.json").read_text())
    f = "full.json" if profile == "full" else f"ablation_{profile}.json"
    overrides = json.loads((CONFIGS / f).read_text())
    if overrides["profile"] != profile or overrides["mode"] != (
        "full" if profile == "full" else "ablation"
    ):
        raise ValueError("Incompatible training profile")
    for k in ("data", "training"):
        cfg[k].update(overrides.pop(k))
    cfg.update(overrides)
    if profile == "full":
        if cfg["data"].get("samples_per_case", 0) < 1 or "train_windows" in cfg["data"]:
            raise ValueError("Full training requires online windows")
    elif (
        cfg["training"]["epochs"] != 10
        or cfg["data"]["train_windows"] != 1
        or cfg["data"]["dev_windows"] != 1
    ):
        raise ValueError("Paired ablations use one fixed window for ten epochs")
    return cfg


def parser(description, *, variants=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--manifest",
        type=Path,
        default=os.getenv("FLOW_MANIFEST", str(ROOT / "experiments/paper/inputs/final_dataset_manifest.csv")),
    )
    paths = p.add_mutually_exclusive_group()
    paths.add_argument(
        "--mapping", type=Path, help="Private target_file to source_file CSV"
    )
    paths.add_argument(
        "--dataset-root",
        type=Path,
        help="Flat copy with one directory per manifest case ID",
    )
    p.add_argument(
        "--output", type=Path, default=os.getenv("FLOW_OUTPUT", str(ROOT / "outputs"))
    )
    p.add_argument(
        "--name",
        default="default",
        help="An isolated run name for a new seed or configuration",
    )
    if variants:
        p.add_argument(
            "--only", nargs="+", metavar="VARIANT", help="One or more independent variants"
        )
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--plan",
        action="store_true",
        help="Read metadata only, no MRI access, no training",
    )
    return p


def pick_variants(cfg, names):
    names = names or cfg["order"]
    canonical = [{"E4": "B0", "E5_noA": "B5"}.get(n, n) for n in names]
    if (
        not canonical
        or len(canonical) != len(set(canonical))
        or not set(canonical) <= cfg["experiments"].keys()
    ):
        raise ValueError(
            f"Select distinct variants from {list(cfg['experiments'])}, E4=B0 and E5_noA=B5"
        )
    return canonical


def train_cases(cases, cfg):
    train = [c for c in cases if c["dataset_group"] == "train"]
    keys = [c["case_id"] for c in train]
    inventory = cfg["train_inventory"]
    fingerprint = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
    if (
        len(keys) != inventory["count"]
        or len(set(keys)) != len(keys)
        or fingerprint != inventory["sha256"]
    ):
        raise ValueError(
            "Incomplete or changed Train cohort. Supply the original manifest including all Train cases."
        )
    for c in train:
        if not set(INPUTS) <= c["files"].keys() or not re.fullmatch(
            r"[A-Za-z0-9_]+", c["case_id"]
        ):
            raise ValueError("Invalid training record")
        e, nt, _, _, _, nx = shape_for(c)
        if e != 4 or nt < cfg["data"]["frames"] or nx < cfg["data"]["x_slices"]:
            raise ValueError(f"Invalid declared input dimensions for {c['case_id']}")
    return train


def load_dataset(args, cfg):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name):
        raise ValueError("Use letters, digits, underscores or hyphens for --name")
    if not args.manifest.is_file():
        raise FileNotFoundError(
            "Pass --manifest or set FLOW_MANIFEST to the original dataset manifest"
        )
    if args.mapping is None and args.dataset_root is None:
        if os.getenv("FLOW_MAPPING"):
            args.mapping = Path(os.environ["FLOW_MAPPING"])
        elif os.getenv("FLOW_DATA_ROOT"):
            args.dataset_root = Path(os.environ["FLOW_DATA_ROOT"])
    cases, _ = read_manifest(args.manifest, args.mapping)
    train = train_cases(cases, cfg)
    protected = {args.manifest.resolve().parent}
    if args.mapping:
        protected.add(args.mapping.resolve().parent)
    if args.dataset_root:
        protected.add(args.dataset_root.resolve())
        for case in train:
            case["files"] = {
                name: str(args.dataset_root / case["case_id"] / name)
                for name in case["files"]
            }
    # Only Train paths are examined, never the contents of held-out records.
    out = args.output.expanduser().resolve() / cfg["profile"] / args.name
    for case in train:
        protected.add(Path(case["directory"]).parent)
        protected.update(Path(case["files"][name]).absolute().parent for name in INPUTS)
    if any(
        out == p or out.is_relative_to(p) or p.is_relative_to(out) for p in protected
    ):
        raise ValueError("Keep outputs separate from inputs and source directories")
    if out.resolve() != out:
        raise ValueError("Run directory cannot be a symlink")
    GUARD.output_root = out
    return cases, train, GUARD.check(out)


def check_sources(cases):
    for c in cases:
        if c["dataset_group"] != "train":
            raise ValueError("Held-out source refused")
        for name in INPUTS:
            path = Path(c["files"][name])
            if not path.is_file() or path.stat().st_size <= 0:
                raise FileNotFoundError(
                    f"Missing Train input for {c['case_id']}: {name}"
                )
        store = h5_store(c)
        if store is not None and not store.is_file():
            raise FileNotFoundError(f"Missing HDF5 store for {c['case_id']}: {store}")


def provenance(cfg, args):
    files = [
        *HERE.glob("*.py"),
        *(ROOT / "experiments/paper/common").glob("*.py"),
        ROOT / "scripts/models/flowvn_mixer.py",
        VENDOR / "CUT-4DFlow/src/training/loss.py",
    ]
    files.extend(
        FLOW / f
        for f in (
            "models/flowmodl.py",
            "utils/metrics.py",
            "utils/sense.py",
            "losses.py",
            "configs/model/flowmodl.yaml",
            "configs/loss/composite.yaml",
        )
    )
    # Recorded only when set, so signatures of raw-file runs are unchanged.
    h5 = {"h5_root": str(Path(os.environ["FLOW_H5_ROOT"]).resolve())} if os.getenv("FLOW_H5_ROOT") else {}
    return dict(
        **h5,
        config=cfg,
        manifest=sha256(args.manifest),
        mapping=sha256(args.mapping) if args.mapping else None,
        dataset_root=str(args.dataset_root.resolve()) if args.dataset_root else None,
        masks=sampler(cfg).provenance()["sha256"],
        files={str(f.relative_to(ROOT)): sha256(f) for f in sorted(files)},
    )


def freeze(root, spec):
    GUARD.directory(root)
    with locked(root):
        path = GUARD.check(root / "run.json")
        if path.is_file():
            if json.loads(path.read_text()) != spec:
                raise RuntimeError(
                    "Code, config, cohort or inputs changed. Use a new --name."
                )
        else:
            GUARD.json(path, spec)
        return {"run": sha256(path)}


def compute_device(name):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device. Use --plan to validate metadata only.")
        torch.cuda.set_device(device if device.index is not None else 0)
    return device
