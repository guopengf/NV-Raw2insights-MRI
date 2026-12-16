"""Train B8F or a matched baseline on every original Train case, directly from raw MRI."""

import os

from full_data import FullReader
from trainer import locked, run
from windows import GUARD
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


def main():
    os.umask(0o077)
    p = parser(__doc__)
    p.add_argument(
        "--x-slices",
        type=int,
        help="Change the readout crop to fit VRAM without reducing the cohort",
    )
    args = p.parse_args()
    cfg = read_config("full")
    if args.x_slices is not None:
        if args.x_slices < 1:
            p.error("Readout width must be positive")
        cfg["data"]["x_slices"] = args.x_slices
    names = pick_variants(cfg, args.only)
    cases, train, root = load_dataset(args, cfg)
    held = {
        tuple(c["case_id"].split("_")[:2])
        for c in cases
        if c["dataset_group"] != "train"
    }
    overlap = sum(tuple(c["case_id"].split("_")[:2]) in held for c in train)
    d, t = cfg["data"], cfg["training"]
    steps = len(train) * d["samples_per_case"]
    print(f"FULL | {names} | {len(train)} Train, 0 dev, no test reads | {root}")
    print(
        f"{t['epochs']} epochs x {steps} updates. {d['samples_per_case']} new windows/case/epoch, T={d['frames']}, X={d['x_slices']}"
    )
    print(
        f"{overlap} Train records share center/subject keys with held-out metadata. Original Train labels retained."
    )
    if args.plan:
        return
    device = compute_device(args.device)
    check_sources(train)
    sig = freeze(root, provenance(cfg, args))
    for name in names:
        with locked(GUARD.directory(root / name)):
            run(root, cfg, {"train": train}, name, device, FullReader(cfg, device), sig)


if __name__ == "__main__":
    main()
