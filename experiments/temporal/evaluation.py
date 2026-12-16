"""Zero-training schedules, complete-case inference and official scoring."""

from types import SimpleNamespace
import hashlib
import json
import math
from pathlib import Path
import h5py
import numpy as np
import torch
from cache import ChunkFrames
from cohort import subject_id
from model import make_sense_ops
from windows import (
    GUARD,
    as_complex,
    read_params,
    sampler,
    shape_for,
    stats,
    sha256,
    plan_windows,
)
from schedule import from_hybrid, probe_rows, reconstruct
from observations import get_grid, verify_encoding
from official import Official
from report import write_csv
from transfer import construct, options


from audit import describe, membership, reference, summarize


def choose(args, pairs, cases):
    if args.action == "test":
        pool = [c for c in cases if c["dataset_group"] == args.group]
        if not pool:
            raise ValueError("Requested split unavailable")
        if args.dataset_root:
            for c in pool:
                c["files"] = {
                    n: str(args.dataset_root / c["case_id"] / n) for n in c["files"]
                }
    else:
        pool = [c for r, c in pairs if r == "dev"]
    if args.case:
        pool = [c for c in pool if c["case_id"] in args.case]
        if len(pool) != len(set(args.case)):
            raise ValueError("Unknown case or case outside selected evaluation cohort")
    pool = [c for c in pool if shape_for(c)[1] >= args.frames_from]
    if not pool:
        raise ValueError(
            "No matching evaluation cases. Use quick/scale for internal development evaluation"
        )
    return sorted(pool, key=lambda c: (math.prod(shape_for(c)), c["case_id"]))[
        : args.limit
    ]


def pattern(data, paper, cfg, args, r):
    if args.mask_family == "official":
        return paper.data.FullCase.fixed_mask(data, r, cfg["seed"])
    _, nt, _, nz, ny, _ = data.shape
    other = {**cfg, "data": {**cfg["data"], "dev_method": args.mask_family}}
    mask, info = sampler(other, r).get(data.case["case_id"], 0, nt, nz, ny)
    mask = np.broadcast_to(mask, (nt, nz, ny)).astype(np.uint8)
    return mask, dict(
        sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
        method=args.mask_family,
        actual_R=mask.size / mask.sum().item(),
        seed=info["seed"],
    )


def dev_slab(case, root, cfg):
    if case["dataset_group"] != "train":
        raise ValueError("Disallowed in diagnostic mode")
    key = case["case_id"]
    shape = shape_for(case)
    paths = case["files"]
    before = stats(case)
    with h5py.File(paths["segmask.mat"], "r") as f:
        seg = f["segmask"][...] > 0.5
    xs = plan_windows(key, shape, seg, cfg, "dev")[0][0]
    ids = np.arange(shape[1])
    with h5py.File(paths["kdata_full.mat"], "r", rdcc_nbytes=64 * 1024**2) as f:
        d = f["kdata_full"]
        if list(d.shape) != shape:
            raise ValueError("Shape mismatch")
        data = ChunkFrames(d, [(xs, ids, None, None)], 512 * 1024**2).read(0, ids, xs)
    with h5py.File(paths["coilmap.mat"], "r") as f:
        maps = as_complex(f["coilmap"][...]).transpose(0, 3, 1, 2)[:, xs]
    maps /= np.linalg.norm(maps, axis=0, keepdims=True).clip(1e-8)
    maps_t = torch.from_numpy(maps).permute(0, 2, 3, 1)[None]
    _, fh = make_sense_ops(maps_t, decouple_readout=True)
    gt = torch.cat(
        [
            fh(torch.from_numpy(data[:, i : i + 3]).permute(0, 2, 1, 4, 5, 3)[None])[0]
            for i in range(0, len(ids), 3)
        ],
        1,
    )
    if before != stats(case):
        raise RuntimeError("Source changed")
    return SimpleNamespace(
        shape=shape,
        case=case,
        guard=GUARD,
        directory=root / "probe_cache" / key,
        hybrid=data,
        coils=maps,
        gt=gt,
        roi=torch.from_numpy(seg[..., xs]),
        xs=xs,
    )


def waveform(paper, data, result, q):
    """Corrected high-quantile speed in ROI, not volumetric flow."""
    seg = data.segmentation().astype(bool)
    corr = paper.evaluation.load_array(data.case["files"]["corrmap.npz"]).real[
        :, :, seg
    ]
    venc = np.array(list(map(float, data.params["VENC"].split(";"))))[:, None, None]

    def trace(img):
        vessel = img[:, :, seg]
        phase = np.angle(vessel[1:] * np.exp(-1j * corr) * np.conj(vessel[:1]))
        return np.quantile(np.linalg.norm(phase * venc / np.pi, axis=0), q, axis=1)

    a, b = trace(data.gt), trace(result)
    return dict(
        peak_abs=float(abs(b.max() - a.max())),
        peak_frame_abs=int(abs(b.argmax() - a.argmax())),
        waveform_nrmse=float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-8)),
        speed_target=a.tolist(),
        speed_recon=b.tolist(),
    )


def full_prediction(data, paper, net, mask, grid, r, device, args, settings):
    nt, nx = data.shape[1], data.shape[-1]
    width = min(nx, args.inference_x)
    vals = list(map(float, data.params["VENC"].split(";")))
    out = np.empty_like(data.gt, subok=False)
    acc = paper.schedule.Assembly(out, np.zeros((nt, nx), dtype=np.uint16))
    costs = []
    for x0 in range(0, nx, width):
        start = min(x0, nx - width)
        slices = slice(start, start + width)
        slab = from_hybrid(
            data.hybrid[:, :, :, slices], data.coils[:, slices], mask, vals, r, grid
        )
        ids = np.arange(nt)
        scale = slab.common_scale(ids) if args.scale == "shared" else None
        pred, _, cost = reconstruct(
            net,
            slab,
            ids,
            device,
            args.schedule,
            settings["schedules"][args.schedule],
            scale,
        )
        costs.append(cost)
        pos = paper.schedule.Window(
            ids, np.arange(start, start + width), ids, np.arange(x0 - start, width)
        )
        acc.add(pred.permute(0, 1, 4, 2, 3).numpy()[None], pos, 1.0)
        del pred, slab
    checks = acc.finish()
    return out, dict(
        **checks,
        slabs=len(costs),
        seconds=sum(c["seconds"] for c in costs),
        frames_s=nt / sum(c["seconds"] for c in costs),
        peak_gib=max((c["peak_gib"] or 0 for c in costs)) or None,
        scale_min=min(c["scale_min"] for c in costs),
        scale_max=max(c["scale_max"] for c in costs),
        attention_frames=costs[0]["attention_frames"],
    )


def inference_model(cfg, args, name, device):
    if not args.checkpoint:
        if name != "continue" or not args.teacher:
            raise ValueError(
                "Use --teacher for the original network, --checkpoint for trained variants"
            )
        return construct(cfg, name, device, teacher=args.teacher)[0].eval()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    opts = options(cfg, name)
    meta = ck["model_config"]
    original = (
        not (opts.get("D") or opts.get("E"))
        and ck["experiment"] == opts["base"]
        and "temporal" not in meta
    )
    if not original and (ck["experiment"] != name or meta.get("temporal") != opts):
        raise ValueError("Wrong checkpoint variant or settings")
    net = construct(cfg, name, device, False)[0]
    net.load_state_dict(ck["model"], strict=True)
    return net.eval()


@torch.no_grad()
def evaluate_scans(args, cfg, cases, pairs, root, names, device, times):
    if len(names) != 1:
        raise ValueError("Choose one model per inference run")
    name = names[0]
    pool = choose(args, pairs, cases)
    if args.action != "probe":
        # Do this before the first reconstruction to avoid reporting a convenient subset.
        stale = [
            c["case_id"]
            for c in pool
            if any(
                Path(c["files"][Path(row["target_file"]).name]).stat().st_size
                != int(row["size_bytes"])
                for row in c["rows"]
            )
        ]
        if stale:
            raise ValueError(
                f"{len(stale)}/{len(pool)} cases have unverified manifest sizes, beginning with {stale[0]}. Check source mapping before official scoring."
            )
    paper = Official(args.paper_root, args.eval_dir)
    opts = options(cfg, name)
    settings = json.loads(args.inference.read_text())
    rates = args.rates or settings["rates"]
    if len(set(rates)) != len(rates):
        raise ValueError("Duplicate rate")
    net = inference_model(cfg, args, name, device)
    folder = GUARD.directory(root / "evaluations" / args.tag / name)
    identity = dict(
        variant=name,
        checkpoint=sha256(args.checkpoint or args.teacher),
        schedule=args.schedule,
        scale=args.scale,
        rates=rates,
        action=args.action,
        group=args.group,
        settings=settings,
        fp32=args.fp32,
        mask_family=args.mask_family,
        cases=[c["case_id"] for c in pool],
        inference_x=args.inference_x,
        temporal=opts,
        time_sha=sha256(args.timing) if args.timing else None,
        official=paper.settings,
    )
    marker = GUARD.check(folder / "identity.json")
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError("Use a fresh --tag for a different evaluation")
    GUARD.json(marker, identity)
    rows = []
    ref = reference(cases) if args.action != "probe" else None
    train_keys = {
        subject_id(c["case_id"]) for c in cases if c["dataset_group"] == "train"
    }
    for case in pool:
        key = case["case_id"]
        meta = read_params(case["files"]["params.csv"])
        verify_encoding(meta)
        grid = get_grid(shape_for(case)[1], device, times, key, opts["timing"])
        detail = dict(
            **describe(case, meta), time_unit=grid.unit, cyclic=grid.period is not None
        )
        if ref is not None:
            detail.update(membership(detail, ref))
        is_probe = args.action == "probe"
        data = dev_slab(case, root, cfg) if is_probe else paper.load(case, root)
        for r in rates:
            mask, info = pattern(data, paper, cfg, args, r)
            row = dict(
                case=key,
                R=r,
                model=(name if args.checkpoint else "frozen"),
                group=case["dataset_group"],
                **detail,
                shared_train_proxy=subject_id(key) in train_keys,
                mask_sha=info["sha256"],
                mask=info["method"],
                actual_R=info["actual_R"],
            )
            file = folder / f"{key}_R{r}.json"
            if is_probe:
                slab = from_hybrid(
                    data.hybrid,
                    data.coils,
                    mask,
                    list(map(float, meta["VENC"].split(";"))),
                    r,
                    grid,
                )
                tests = probe_rows(net, slab, data.gt, data.roi, device, settings, True)
                GUARD.json(
                    file,
                    dict(**row, diagnostic=True, xs=data.xs.tolist(), trials=tests),
                )
                for result in tests:
                    rows.append(
                        {
                            **row,
                            **{
                                k: result.get(k)
                                for k in (
                                    "schedule",
                                    "normalization",
                                    "status",
                                    "seconds",
                                    "peak_gib",
                                    "ang_deg",
                                    "relerr",
                                    "nrmse",
                                )
                            },
                        }
                    )
                    print(
                        r,
                        result["schedule"],
                        result["normalization"],
                        result.get("relerr"),
                        result.get("ang_deg"),
                    )
                del slab
            else:
                pred, cost = full_prediction(
                    data, paper, net, mask, grid, r, device, args, settings
                )
                scores = paper.score(data, pred)
                trace = waveform(paper, data, pred, settings["peak_quantile"])
                data.assert_unchanged()
                if args.save_recon:
                    np.save(
                        GUARD.check(file.with_suffix(".npy")), pred, allow_pickle=False
                    )
                row.update(
                    **cost,
                    **scores,
                    **{k: v for k, v in trace.items() if not isinstance(v, list)},
                )
                GUARD.json(file, dict(**row, waveform=trace))
                rows.append(row)
                print(key, r, cost, scores)
                del pred
        del data
    write_csv(folder / "results.csv", rows)
    if ref is not None:
        summarize(rows, folder)
    print("Saved", folder)
