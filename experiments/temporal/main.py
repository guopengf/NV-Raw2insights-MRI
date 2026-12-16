"""Run temporal experiments. No default full training or held-out inference."""

import os
from pathlib import Path
from workflow import parser
from setup_run import CONFIG, setup, windows_for


def main():
    os.umask(0o077)
    p = parser(__doc__)
    p.set_defaults(name="temporal_v1")
    p.add_argument(
        "action",
        choices=[
            "prepare",
            "train",
            "validate",
            "baseline",
            "probe",
            "infer",
            "test",
            "check",
            "audit",
        ],
    )
    p.add_argument("--profile", choices=["quick", "scale", "full"], default="quick")
    p.add_argument("--config", type=Path, default=CONFIG / "experiments.json")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--x-slices", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--scratch", action="store_true")
    p.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Keep the pretrained FlowMoDL fixed and optimize only added modules.",
    )
    p.add_argument("--teacher", type=Path, default=os.getenv("FLOW_TEACHER"))
    p.add_argument("--pause-step", type=int)
    p.add_argument("--timing", type=Path)
    p.add_argument("--paper-root", type=Path, default=os.getenv("FLOW_PAPER_ROOT"))
    p.add_argument("--eval-dir", type=Path)
    p.add_argument("--inference", type=Path, default=CONFIG / "inference.json")
    p.add_argument(
        "--schedule",
        choices=["tile", "legacy", "overlap", "long", "full"],
        default="tile",
    )
    p.add_argument("--scale", choices=["shared", "window"], default="window")
    p.add_argument("--rates", type=int, nargs="+", choices=[10, 20, 30, 40, 50])
    p.add_argument("--group", choices=["ordinary_test", "focused_test"])
    p.add_argument("--case", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--frames-from", type=int, default=0)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tag", default="v1")
    p.add_argument(
        "--mask-family",
        choices=["official", "gaussian", "pr4d", "pseudo", "uih"],
        default="official",
    )
    p.add_argument("--inference-x", type=int, default=64)
    p.add_argument("--save-recon", action="store_true")
    args = p.parse_args()
    if args.freeze_backbone and (
        args.scratch or args.action not in {"train", "validate"} or not args.only
    ):
        p.error("--freeze-backbone requires train/validate, --only and pretrained initialization")
    if args.action != "train" and (args.resume or args.pause_step is not None):
        p.error("--resume and --pause-step are for training only")
    if args.action == "train" and args.profile == "full" and not args.only:
        p.error("Full training needs explicit --only variants")
    if (
        args.limit is not None
        and args.limit < 1
        or args.workers < 1
        or args.inference_x < 1
    ):
        p.error("Positive limits required")
    if (args.action == "test") != bool(args.group):
        p.error("Only test requires an explicit held-out --group")
    if args.action == "baseline" and (
        args.scratch or args.only or args.profile == "full"
    ):
        p.error(
            "baseline scores the frozen teacher on quick/scale dev with no --only or --scratch"
        )
    if args.action == "test" and args.mask_family != "official":
        p.error("Official test uses the locked evaluation masks")
    if args.action in {"train", "validate", "prepare", "check", "baseline"} and (
        args.case or args.limit or args.frames_from or args.checkpoint
    ):
        p.error("Training/validation use frozen cohorts and their own checkpoints")
    if args.action in {"infer", "probe", "test"} and args.scratch:
        p.error("Inference needs a teacher or an explicit --checkpoint")
    import re

    if not re.fullmatch("[a-zA-Z0-9_-]+", args.tag):
        p.error("Use a simple --tag")
    cfg, cases, root, pairs = setup(args)
    if args.freeze_backbone:
        if set(args.only) & {"continue", "cut"}:
            p.error("Frozen continue/cut have no new parameters. Use baseline for the teacher.")
        cfg["training"]["freeze_backbone"] = True
    if args.action == "prepare":
        if not args.plan:
            windows_for(cfg, args, root, pairs)
        return
    from run import dispatch

    dispatch(args, cfg, cases, root, pairs)


if __name__ == "__main__":
    main()
