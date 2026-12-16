"""Materialize a single fixed window per record for the paired short runs."""

import json
import multiprocessing as mp
import random
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import windows
from scipy import fft
from windows import GUARD, CaseFrames, as_complex, build_case, sampler, sha256, stats


class ChunkFrames(CaseFrames):
    """Read each compressed E/T chunk once, using spatial tiles to bound RAM."""

    def read(self, window, ts, xs):
        d = self.raw
        if not d.chunks or d.chunks[:2] != d.shape[:2] or self.plan:
            return super().read(window, ts, xs)
        ne, nt, nc, nz, ny, nx = d.shape
        dz, dy = d.chunks[3:5]
        stripe = ne * nt * nc * dz * dy * nx * d.dtype.itemsize
        # If a single aligned stripe exceeds
        # the working memory limit, retain the original per-frame reader.
        if stripe > self.limit or (dz == nz and dy == ny):
            return super().read(window, ts, xs)
        print(f"Packed read {d.shape} chunks={d.chunks}", flush=True)
        step = dy * max(1, (self.limit // 2) // stripe)
        out = np.empty((ne, len(ts), nc, len(xs), nz, ny), dtype=np.complex64)
        for z in range(0, nz, dz):
            zs = slice(z, min(nz, z + dz))
            for y in range(0, ny, step):
                ys = slice(y, min(ny, y + step))
                tile = d[:, :, :, zs, ys, :]
                for i, t in enumerate(ts):
                    values = as_complex(tile[:, int(t)])
                    hybrid = fft.fftshift(
                        fft.ifft(fft.ifftshift(values, axes=-1), axis=-1, norm="ortho"),
                        axes=-1,
                    )
                    out[:, i, :, :, zs, ys] = np.take(hybrid, xs, axis=-1).transpose(
                        0, 1, 4, 2, 3
                    )
                del tile
        return out


def verified(record, role, case, folder):
    cid = case["case_id"]
    if (
        case["dataset_group"] != "train"
        or record["role"] != role
        or record["id"] != cid
        or len(record["windows"]) != 1
        or record["windows"][0]["file"] != cid + "_w0.pt"
    ):
        raise RuntimeError(f"Unexpected window identity for {cid}")
    path = GUARD.check(folder / (cid + "_w0.pt"))
    if (
        record["inputs"] != stats(case)
        or sha256(path) != record["windows"][0]["sha256"]
    ):
        raise RuntimeError(f"Window or raw source changed for {cid}")
    return record


def materialize(cfg, role, case, folder):
    if case["dataset_group"] != "train" or role not in ("train", "dev"):
        raise ValueError("Only original Train cases can be cached")
    start = time.monotonic()
    cid = case["case_id"]
    marker = GUARD.check(folder / (cid + ".json"))
    if marker.exists():
        rec = verified(json.loads(marker.read_text()), role, case, folder)
        method = "resume"
    else:
        method = "build"
        validation = (
            [sampler(cfg, r) for r in cfg["data"]["dev_rates"]] if role == "dev" else []
        )
        rec = build_case(cfg, case, role, folder, sampler(cfg), validation)
        GUARD.json(marker, rec)
    print(f"Ready {cid} {role} {method} {time.monotonic() - start:.1f}s", flush=True)
    return rec


def init_worker(root):
    GUARD.output_root = root.resolve()
    torch.set_num_threads(1)
    # Only in spawned prefetch workers. Keep the v1 builder, masks and
    # on-disk fingerprints intact, changing only its HDF5 frame reader.
    windows.CaseFrames = ChunkFrames


def build(cfg, role, case, folder):
    for attempt in range(3):
        try:
            return materialize(cfg, role, case, folder)
        except Exception:
            traceback.print_exc()
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))


def populate(root, spec, pairs, workers):
    cfg = spec["config"]
    out = GUARD.check(root / "cache_spec.json")
    if out.exists():
        if json.loads(out.read_text()) != spec:
            raise RuntimeError("This run is frozen. Inputs or code changed.")
    else:
        if shutil.disk_usage(root).free < spec["estimated_bytes"] + 5 * 2**30:
            raise OSError("Insufficient space")
        GUARD.json(out, spec)
    folder = GUARD.directory(root / "windows")
    order = [p for p in pairs if p[0] == "train"]
    random.Random(cfg["seed"] + 1).shuffle(order)
    order.extend(
        p
        for r in ("dev", "monitor")
        for p in pairs
        if spec["roles"][p[1]["case_id"]] == r
    )
    records = {}
    errors = {}
    total = 0

    def status(state):
        GUARD.json(
            root / "cache_status.json",
            dict(
                state=state,
                ready=len(records),
                total=len(pairs),
                bytes=total,
                errors=errors,
            ),
        )

    status("building")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=init_worker,
        initargs=(root,),
    ) as pool:
        jobs = {pool.submit(build, cfg, r, c, folder): c["case_id"] for r, c in order}
        for job in as_completed(jobs):
            key = jobs[job]
            try:
                rec = job.result()
                total += (folder / rec["windows"][0]["file"]).stat().st_size
                records[key] = rec
            except Exception as e:
                errors[key] = repr(e)
                traceback.print_exc()
            status("building")
    if errors:
        raise RuntimeError(f"{len(errors)} cache failures, no records skipped")
    ordered = [records[c["case_id"]] for _, c in pairs]
    for rec, (_, c) in zip(ordered, pairs):
        if rec["inputs"] != stats(c):
            raise RuntimeError("Source changed: " + rec["id"])
    GUARD.json(root / "windows.json", ordered)
    status("complete")
    print(f"Cache complete {len(ordered)} windows {total / 1e9:.3f} GB")
