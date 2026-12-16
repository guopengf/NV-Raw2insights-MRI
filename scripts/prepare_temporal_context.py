"""Warm measured-only E caches in bounded CPU workers for a prepared short run."""

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic

import torch
from workflow import parser
from setup_run import CONFIG, setup, windows_for
from observations import Reader
from transfer import options


def warm(cfg, root, pair, path, name, times):
    torch.set_num_threads(1)
    os.umask(0o077)
    role, case = pair
    key = case["case_id"]
    reader = Reader(cfg, root, [pair], options(cfg, name), torch.device("cpu"), times)
    win = reader.window(key, path, role)
    for i in range(len(win["masks"])):
        reader.batch(key, win, i, i if role == "train" else None, False)
    return len(win["masks"])


def main():
    os.umask(0o077)
    p = parser(__doc__)
    p.set_defaults(name="temporal_v1")
    p.add_argument("--profile", default="quick", choices=["quick", "scale"])
    p.add_argument("--config", type=Path, default=CONFIG / "experiments.json")
    p.add_argument("--epochs", type=int)
    p.add_argument("--x-slices", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--timing", type=Path)
    p.set_defaults(scratch=False, fp32=False)
    args = p.parse_args()
    cfg, _, root, pairs = setup(args)
    names = args.only or ["cycle"]
    if len(names) != 1 or not options(cfg, names[0]).get("E") or args.workers < 1:
        p.error("Choose one E variant and a positive worker count")
    if args.plan:
        return
    source = windows_for(cfg, args, root, pairs)
    times = json.loads(args.timing.read_text()) if args.timing else {}
    by_key = {k: p for group in source.values() for k, p in group}
    start = monotonic()
    total = 0
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(
                warm, cfg, root, pair, by_key[pair[1]["case_id"]], names[0], times
            )
            for pair in pairs
        ]
        for i, future in enumerate(as_completed(futures), 1):
            total += future.result()
            print(
                f"{i}/{len(pairs)} scans, {total} masks, {monotonic() - start:.1f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
