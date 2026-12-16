"""Full-cohort, online-mask training of one model or a matched series of ablations."""

import json
import os
from pathlib import Path

from run import dispatch
from setup_run import CONFIG, setup
from workflow import parser
from experiments.paper.common.online_sampling import METHODS


def full_budget(cfg, pairs):
    data, sampling = cfg["data"], cfg["online_undersampling"]
    roles = {c["case_id"] for role, c in pairs if role == c["dataset_group"] == "train"}
    if (
        cfg["profile"] != "full"
        or cfg["mode"] != "full"
        or len(roles) != len(pairs)
        or len(roles) != cfg["train_inventory"]["count"]
    ):
        raise ValueError("Full training requires all original Train scans exactly once")
    if (
        not sampling.get("enabled")
        or tuple(sampling["methods"]) != METHODS
        or sampling["rate_mode"] != "continuous"
        or sampling["rate_range"] != [10, 50]
    ):
        raise ValueError(
            "Expected Gaussian, PR4D, pseudo, UIH and continuous R in [10,50]"
        )
    return len(roles) * data["samples_per_case"]


def main():
    os.umask(0o077)
    p = parser(__doc__)
    p.allow_abbrev = False
    p.set_defaults(action="train", profile="full", workers=1, name=None)
    p.add_argument(
        "--ablation",
        action="store_true",
        help="Use the matched full suite unless --only is set",
    )
    p.add_argument("--config", type=Path, default=CONFIG / "experiments.json")
    p.add_argument("--teacher", type=Path, default=os.getenv("FLOW_TEACHER"))
    p.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Keep the original FlowMoDL fixed and update only selected additions.",
    )
    p.add_argument(
        "--scratch",
        action="store_true",
        help="Use random initialization and the original full curriculum",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Restore this run's last.pt. Select an interrupted variant with --only",
    )
    p.add_argument("--epochs", type=int)
    p.add_argument("--x-slices", type=int)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--timing", type=Path)
    p.add_argument("--pause-step", type=int)
    args = p.parse_args()
    recipe = json.loads((CONFIG / "full_suite.json").read_text())
    args.name = args.name or ("temporal_ablation" if args.ablation else "temporal_full")
    args.only = args.only or (
        recipe["ablations"] if args.ablation else [recipe["model"]]
    )
    if args.freeze_backbone and (args.scratch or set(args.only) & {"continue", "cut"}):
        p.error("Frozen training requires a teacher and variants with trainable additions")
    if args.pause_step is not None and (args.pause_step < 1 or len(args.only) != 1):
        p.error("--pause-step requires a single variant and a positive step")
    cfg, cases, root, pairs = setup(args)
    if args.freeze_backbone:
        cfg["training"]["freeze_backbone"] = True
    steps = full_budget(cfg, pairs)
    data = cfg["data"]
    print(
        f"FULL | {len(pairs)} Train x {data['samples_per_case']} windows = {steps} steps/epoch/model | "
        f"{cfg['training']['epochs']} epochs | T={data['frames']} X={data['x_slices']} | "
        f"{len(args.only)} model(s) | no held-out images"
    )
    print(
        "Online per scan and epoch | gaussian, pr4d, pseudo, uih | continuous R in [10,50] | "
        "same mask across encodings, coils and readout crops"
    )
    print(
        "Initialization:",
        "resume" if args.resume else "scratch" if args.scratch else "FlowMoDL weights",
    )
    if args.freeze_backbone:
        print("FlowMoDL remains frozen. Only the selected additions are optimized.")
    dispatch(args, cfg, cases, root, pairs)


if __name__ == "__main__":
    main()
