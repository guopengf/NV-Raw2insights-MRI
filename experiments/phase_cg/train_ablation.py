"""Reproduce the reduced, paired ten-epoch runs from private Train data."""

import json
import multiprocessing as mp
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
from cache import populate
from cohort import reduced_cohort
from report import report
from trainer import CachedReader, audit_attention, locked, run
from windows import GUARD, estimate, sha256, stats
from workflow import (
    check_sources,
    compute_device,
    freeze,
    load_dataset,
    parser,
    pick_variants,
    provenance,
    read_config,
)


def prepare(cfg, root, pairs, roles, spec, workers):
    with locked(GUARD.directory(root / "preparation")):
        index = root / "windows.json"
        if not index.exists():
            populate(root, spec, pairs, workers)
        records = json.loads(index.read_text())
        if [(r["role"], r["id"]) for r in records] != [
            (role, c["case_id"]) for role, c in pairs
        ]:
            raise ValueError("Cache does not match the frozen paired cohort")
        groups = {"train": [], "dev": [], "monitor": []}
        for record, (_, case) in zip(records, pairs):
            key = case["case_id"]
            marker = GUARD.check(root / "windows" / (key + ".json"))
            if record != json.loads(marker.read_text()) or record["inputs"] != stats(
                case
            ):
                raise RuntimeError(f"Cache record or source changed: {key}")
            groups[roles[key]].append(
                (key, GUARD.check(root / "windows" / (key + "_w0.pt")))
            )
        return groups


def main():
    os.umask(0o077)
    p = parser(__doc__)
    p.add_argument("--profile", choices=["scale", "quick"], default="scale")
    p.add_argument(
        "--gpus",
        type=int,
        nargs="+",
        help="One independent queue per visible CUDA index",
    )
    p.add_argument("--workers", type=int, help="Parallel CPU cache builders")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--report", action="store_true")
    args = p.parse_args()
    cfg = read_config(args.profile)
    names = pick_variants(cfg, args.only)
    workers = cfg["workers"] if args.workers is None else args.workers
    if workers < 1:
        p.error("At least one cache worker is required")
    cases, _, root = load_dataset(args, cfg)
    pairs, roles = reduced_cohort(cfg, cases)
    size = estimate(cfg, pairs)
    print(
        f"REDUCED {args.profile} | {names} | {dict(Counter(roles.values()))} | {root}"
    )
    print(
        f"10 epochs, {cfg['role_counts']['train']} updates/epoch. Fixed T={cfg['data']['frames']} X={cfg['data']['x_slices']}, estimated tensors {size / 1e9:.2f} GB"
    )
    if args.plan:
        return
    spec = dict(**provenance(cfg, args), roles=roles, estimated_bytes=size)
    if args.report:
        if json.loads((root / "run.json").read_text()) != spec:
            raise ValueError("Results have a different experiment signature")
        with locked(root):
            report(root, cfg)
        return
    if not args.prepare_only:
        if args.gpus:
            if len(set(args.gpus)) != len(args.gpus) or any(
                i < 0 or i >= torch.cuda.device_count() for i in args.gpus
            ):
                p.error("Provide distinct visible GPU indices")
        else:
            compute_device(args.device)
    check_sources([c for _, c in pairs])
    sig = freeze(root, spec)
    groups = prepare(cfg, root, pairs, roles, spec, workers)
    if args.prepare_only:
        return
    sig["windows"] = sha256(root / "windows.json")
    if args.gpus:
        # Assign every variant once. Each GPU owns its own sequential queue.
        jobs = [
            (f"cuda:{idx}", names[i :: len(args.gpus)])
            for i, idx in enumerate(args.gpus)
            if i < len(names)
        ]
        with ProcessPoolExecutor(
            max_workers=len(jobs), mp_context=mp.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(train_variants, root, cfg, groups, sig, device, variants)
                for device, variants in jobs
            ]
            for job in as_completed(futures):
                job.result()
                with locked(root):
                    report(root, cfg)
    else:
        for name in names:
            train_variants(root, cfg, groups, sig, args.device, [name])
            with locked(root):
                report(root, cfg)


def train_variants(root, cfg, groups, sig, device_name, names):
    GUARD.output_root = root
    device = compute_device(device_name)
    os.environ["FLOW_GPU"] = str(device)
    reader = CachedReader(root, device, cfg["training"]["epochs"])
    for name in names:
        with locked(GUARD.directory(root / name)):
            run(root, cfg, groups, name, device, reader, sig)
            if name == "B8F" and not (root / "attention_R50.csv").exists():
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                audit_attention(root, groups["dev"], device)


if __name__ == "__main__":
    main()
