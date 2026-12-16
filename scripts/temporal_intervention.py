"""Paired internal-dev diagnosis at fixed E weights. Restrict features after per-frame adjoints."""

import os
import json
from pathlib import Path
from dataclasses import replace
import torch
from workflow import parser, compute_device
from setup_run import setup, CONFIG, windows_for
from transfer import restore, options
from observations import Reader
from run import validate
from windows import sha256, GUARD
from report import aggregate, write_csv
from scripts.compare_temporal import paired


def restrict_context(ctx):
    """All cached quantities are frame-local. Do not reuse learned full-time features."""
    ids = ctx.local.sort().values
    idx = torch.searchsorted(ctx.observed, ids)
    if not torch.equal(ctx.observed[idx], ids):
        raise ValueError("Missing local observations")
    return replace(
        ctx,
        observed=ids,
        low=ctx.low.index_select(2, idx),
        quality=ctx.quality.index_select(2, idx),
    )


class InterventionReader(Reader):
    local = False

    def batch(self, *args, **kwargs):
        data = super().batch(*args, **kwargs)
        if self.local:
            inputs = data["inputs"]
            data["inputs"] = (*inputs[:-1], restrict_context(inputs[-1]))
        return data


def main():
    os.umask(0o077)
    p = parser(__doc__)
    p.set_defaults(name="temporal_v1", scratch=False, x_slices=None, workers=1)
    p.add_argument("--profile", choices=["quick", "scale"], default="quick")
    p.add_argument("--config", type=Path, default=CONFIG / "experiments.json")
    p.add_argument("--epochs", type=int)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--timing", type=Path)
    args = p.parse_args()
    cfg, _, root, pairs = setup(args)
    names = args.only or ["cycle", "cycle_inr"]
    if not set(names) <= {"cycle", "cycle_inr", "cycle_index"}:
        p.error("Choose a global E-only variant")
    if args.plan:
        return
    spec_path = GUARD.check(root / "run.json")
    spec = json.loads(spec_path.read_text())
    if (
        spec["config"] != cfg
        or spec["times_sha256"] != (sha256(args.timing) if args.timing else None)
        or spec["windows"] != sha256(root / "paired/windows.json")
        or spec["roles"] != {c["case_id"]: role for role, c in pairs}
    ):
        raise ValueError("Training conditions differ")
    times = json.loads(args.timing.read_text()) if args.timing else {}
    groups = windows_for(cfg, args, root, pairs)
    device = compute_device(args.device)
    for name in names:
        folder = root / name
        if not (folder / "done.json").exists():
            raise ValueError("Only completed runs are eligible")
        checkpoint = folder / "last.pt"
        net, _ = restore(cfg, name, device, checkpoint, {"run": sha256(spec_path)})
        reader = InterventionReader(cfg, root, pairs, options(cfg, name), device, times)
        rows = {}
        for scope in ("all", "local", "off"):
            reader.local = scope == "local"
            if scope == "off":
                # Last arm only, in-memory. Never write the modified model.
                with torch.no_grad():
                    for head in net.condition.values():
                        head.weight.zero_()
            rows[scope] = validate(net, reader, groups["dev"], "dev")
            if scope == "all":
                expected = json.loads(
                    (folder / f"epoch_{cfg['training']['epochs']:02d}.json").read_text()
                )["dev"]
                for delta in paired(rows[scope], expected):
                    for key in ("relerr", "ang_deg", "nrmse"):
                        if abs(delta[key + "_delta"]) > 1e-5:
                            raise ValueError(
                                "Unmodified model failed to reproduce its recorded metrics"
                            )
            a = aggregate(rows[scope])
            print(name, scope, *(a[v] for v in ("relerr", "ang_deg", "nrmse")))
        GUARD.json(
            folder / "context_intervention.json",
            dict(checkpoint=sha256(checkpoint), dev=rows),
        )
        write_csv(
            folder / "context_intervention.csv",
            [
                dict(model=name, scope=k, reference="all", **p)
                for k, v in rows.items()
                for p in paired(v, rows["all"])
            ],
        )
        del net


if __name__ == "__main__":
    main()
