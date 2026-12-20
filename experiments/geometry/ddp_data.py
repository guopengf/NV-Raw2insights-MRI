"""Disjoint four-rank scheduling and bounded, read-only prefetch for full Train scans."""

import functools
import queue
import random
import threading

import numpy as np
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from full_data import case_windows
from windows import CaseFrames, make_batch, sampler, shape_for


WORLD_SIZE = 4
WINDOWS = 8


def available_bytes():
    try:
        with open("/proc/meminfo") as f:
            return 1024 * int(next(s for s in f if s.startswith("MemAvailable:")).split()[1])
    except (OSError, StopIteration, ValueError):
        return 0


def buffered_frames(raw, plans, limit, *, packed_limit):
    """Avoid decompressing whole acquisitions on every e,t slice for cross-encoding chunks."""
    if raw.file.mode != "r":
        raise ValueError("Read-only source required")
    room = available_bytes()
    if (
        raw.chunks
        and raw.chunks[0] * raw.chunks[1] >= 10
        and raw.nbytes <= packed_limit
        and room > WORLD_SIZE * (raw.nbytes + limit) + 8 * 2**30
    ):
        data = np.empty(raw.shape, dtype=raw.dtype, order="C")
        raw.read_direct(data)
        data.setflags(write=False)
        raw = data
    return CaseFrames(raw, plans, limit)


def plans(train, epoch, seed):
    """Assign (scan, start, count, logical window id) without DDP padding or dropped examples."""
    n = len(train)
    if n < 6 or n % WORLD_SIZE != 2 or any(a["dataset_group"] != "train" for a in train):
        raise ValueError("Expected the original Train partition")
    sizes = [shape_for(a) for a in train]

    def size(idx):
        _, t, c, z, y, x = sizes[idx]
        return (z * y * c, z * y, x * t)

    rng = random.Random(seed + epoch)
    ids = list(range(n))
    rng.shuffle(ids)
    ids.sort(key=size)
    # Divide the two smallest scans between rank pairs. Keep all other scans on one rank.
    last = ids[:2]
    buckets = [ids[i : i + WORLD_SIZE] for i in range(2, n, WORLD_SIZE)]
    for block in buckets:
        rng.shuffle(block)
    # Interleave acquisition size strata. This avoids long runs of only large or only small cases.
    bins = [buckets[i * len(buckets) // 6 : (i + 1) * len(buckets) // 6] for i in range(6)]
    for group in bins:
        rng.shuffle(group)
    groups = []
    while any(bins):
        cycle = [group.pop() for group in bins if group]
        rng.shuffle(cycle)
        groups += cycle
    schedules = []
    for rank in range(WORLD_SIZE):
        schedule = [
            (block[rank], 0, WINDOWS, (WORLD_SIZE * j + rank) * WINDOWS) for j, block in enumerate(groups)
        ]
        start = (WINDOWS // 2) * (rank // 2)
        schedule.append((last[rank % 2], start, WINDOWS // 2, (n - 2 + rank % 2) * WINDOWS + start))
        schedules.append(schedule)
    pairs = [(i, x) for sh in schedules for i, start, count, _ in sh for x in range(start, start + count)]
    if (
        len(pairs) != n * WINDOWS
        or len(set(pairs)) != len(pairs)
        or any(sum(q[2] for q in sh) != n * WINDOWS // WORLD_SIZE for sh in schedules)
        or sorted(j + i for sh in schedules for _, _, count, j in sh for i in range(count))
        != list(range(n * WINDOWS))
    ):
        raise RuntimeError("Non-disjoint training windows")
    return schedules


def load_cpu(cfg, train, epoch, rank, start_at, metadata):
    sampling = sampler(cfg)
    read = functools.partial(buffered_frames, packed_limit=cfg["data"]["packed_read_limit_mib"] * 2**20)
    consumed = 0
    worker = get_worker_info()
    for group, (i, lo, n, code) in enumerate(plans(train, epoch, cfg["seed"])[rank]):
        passed = max(0, start_at - consumed)
        consumed += n
        if passed >= n or (worker and group % worker.num_workers != worker.id):
            continue
        case = train[i]
        geom, spacing, organ = metadata[i]
        stream = case_windows(cfg, case, epoch, lo + passed, sampling, stop=lo + n, frame_reader=read)
        for j, w in enumerate(stream, passed):
            yield i, lo + j, code + j, w, geom, spacing, organ


def prefetch(it, capacity):
    if capacity < 1:
        raise ValueError("A positive prefetch size is required")
    pending = queue.Queue(maxsize=capacity)
    cancel = threading.Event()

    def send(val):
        while not cancel.is_set():
            try:
                pending.put(val, timeout=1)
                return
            except queue.Full:
                pass

    def worker():
        try:
            for v in it:
                if cancel.is_set():
                    break
                send(v)
            send(None)
        except BaseException as ex:
            send(ex)
        finally:
            it.close()

    thread = threading.Thread(target=worker, name="read_only_train", daemon=True)
    thread.start()
    try:
        while True:
            v = pending.get()
            if v is None:
                break
            if isinstance(v, BaseException):
                raise v
            yield v
            del v
    finally:
        cancel.set()
        thread.join(timeout=3)


def to_batch(item, device):
    i, win_id, logical, w, geom, spacing, organ = item
    for k in ("full", "coils", "venc", "roi"):
        w[k] = w[k].unsqueeze(0).to(device)
    b = make_batch(w, 0, True)
    b["geometry"] = geom
    b["descriptor"] = dict(
        mask=w["acquired_mask"],
        ts=w["ts"].tolist(),
        anatomy=organ,
        family=b["method"],
        spacing_xyz_mm=spacing,
    )
    return i, win_id, logical, b


class Lane(IterableDataset):
    """CPU workers own whole scans. Return the original logical update for ordered reduction."""

    def __init__(self, cfg, train, epoch, lane, skip, metadata):
        self.params = (cfg, train, epoch, lane, skip, metadata)

    def __iter__(self):
        cfg, train, epoch, lane, skip, _ = self.params
        group_order = {i: g for g, (i, lo, n, code) in enumerate(plans(train, epoch, cfg["seed"])[lane])}
        for item in load_cpu(*self.params):
            i, window, *_ = item
            slot = group_order[i] * WINDOWS + window
            if group_order[i] == (len(train) - 2) // WORLD_SIZE:
                slot -= (lane // 2) * (WINDOWS // 2)
            yield slot, item


def unchanged(item):
    return item


def ordered(loader, skip):
    pending = {}
    for slot, item in loader:
        if slot < skip or slot in pending:
            raise ValueError("Duplicate training item")
        pending[slot] = item
        while skip in pending:
            yield pending.pop(skip)
            skip += 1
    if pending:
        raise ValueError("Missing training item")


def lanes_for_rank(cfg, train, epoch, rank, skip, metadata):
    world = cfg["training"]["world_size"]
    if WORLD_SIZE % world or not 0 <= rank < world:
        raise ValueError("Inconsistent number of physical ranks")
    streams = []
    for lane in range(rank, WORLD_SIZE, world):
        loader = DataLoader(
            Lane(cfg, train, epoch, lane, skip, metadata),
            batch_size=None,
            num_workers=cfg["data"]["workers_per_lane"],
            prefetch_factor=cfg["data"]["prefetch"],
            multiprocessing_context="spawn",
            collate_fn=unchanged,
            pin_memory=False,
            timeout=1200,
        )
        streams.append(ordered(iter(loader), skip))
    return zip(*streams, strict=True)
