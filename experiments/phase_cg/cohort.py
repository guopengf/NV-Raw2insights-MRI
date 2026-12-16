"""Deterministic, proportional case counts. Test cases are inventory entries only."""

import hashlib
import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

SPLITS = ("train", "ordinary_test", "focused_test")


def quotas(counts, target):
    """Largest remainders. Never round every small site up to one."""
    total = sum(counts.values())
    if not 0 <= target <= total or not total:
        raise ValueError(f"Invalid allocation of {target} from {total} cases")
    result = {k: n * target // total for k, n in counts.items()}
    order = sorted(counts, key=lambda k: (-(counts[k] * target % total), k))
    for k in order[: target - sum(result.values())]:
        result[k] += 1
    return result


def fields(case):
    return case["case_id"].split("_", 2)


def subject(case):
    return tuple(fields(case)[:2])


def subset(cfg, original, cases):
    opt = cfg["quick"]
    original_roles = {c["case_id"]: role for role, c in original}

    # Within the same site and anatomy, prefer the predeclared v1 random draw.
    # This does not depend on which files have been cached or how fast they read.
    def key(case):
        cid = case["case_id"]
        return (
            cid not in original_roles,
            hashlib.sha256(f"{cfg['seed']}/{cid}".encode()).digest(),
        )

    pools = {s: defaultdict(list) for s in SPLITS}
    for c in cases:
        pools[c["dataset_group"]][fields(c)[0]].append(c)
    held = {subject(c) for c in cases if c["dataset_group"] != "train"}
    used, chosen, sites = set(), [], []
    for split in SPLITS:
        centers = pools[split]
        prevalence = Counter(fields(c)[2] for pool in centers.values() for c in pool)
        counts = Counter({k: len(v) for k, v in centers.items()})
        target = max(1, math.floor(sum(counts.values()) / opt["denominator"] + 0.5))
        allocation = quotas(counts, target)
        if split == "train":
            nd = max(1, math.floor(target * opt["dev_fraction"] + 0.5))
            if nd >= target:
                raise ValueError(
                    "Need at least one optimisation and one development case"
                )
            dev = quotas(allocation, nd)
        for site, n in sorted(allocation.items()):
            pool = centers[site]
            by_organ = quotas(Counter(fields(c)[2] for c in pool), n)
            selected = []
            for organ, need in sorted(by_organ.items()):
                for c in sorted(pool, key=key):
                    if not need:
                        break
                    if fields(c)[2] != organ or subject(c) in used:
                        continue
                    if split == "train" and subject(c) in held:
                        continue
                    selected.append(c)
                    used.add(subject(c))
                    need -= 1
                if need:
                    raise ValueError(
                        f"Insufficient disjoint subjects in {split}/{site}/{organ}"
                    )
            num_dev = dev[site] if split == "train" else 0
            # Retain rare anatomies in optimisation, spread development over
            # anatomies within each site, then prefer matching the prior role.
            for i in range(num_dev):
                counts = Counter(fields(c)[2] for c in selected[i:])
                seen = {fields(c)[2] for c in selected[:i]}

                def priority(c):
                    organ = fields(c)[2]
                    prior = original_roles.get(c["case_id"])
                    return (
                        organ in seen,
                        -counts[organ],
                        {"dev": 0, None: 1, "train": 2}[prior],
                        -prevalence[organ],
                        key(c),
                    )

                first = min(selected[i:], key=priority)
                selected.remove(first)
                selected.insert(i, first)
            for i, c in enumerate(selected):
                chosen.append(("dev" if i < num_dev else split, c))
            sites.append(
                dict(
                    split=split,
                    center=site,
                    original=len(pool),
                    selected=n,
                    train=n - num_dev if split == "train" else 0,
                    dev=num_dev,
                    test=n if split != "train" else 0,
                )
            )
    return chosen, sites


def train_only(chosen):
    pairs = [(role, case) for role, case in chosen if role in ("train", "dev")]
    if any(c["dataset_group"] != "train" for _, c in pairs):
        raise ValueError("Refusing to use a held-out case for train/dev")
    return pairs


def select_cases(cfg, cases):
    data = {**cfg["data"], **cfg["quick"]}
    import random

    grouped = defaultdict(lambda: defaultdict(list))
    for case in cases:
        if case["dataset_group"] != "train":
            continue
        center, _, anatomy = case["case_id"].split("_", 2)
        grouped[anatomy][center].append(case)
    chosen, used = [], set()
    rng = random.Random(cfg["seed"])
    for organ in data["organs"]:
        pools = grouped[organ]
        order = sorted(pools)
        rng.shuffle(order)
        for center in order:
            rng.shuffle(pools[center])
        pool = []
        # Round-robin sites within anatomy, using each centre/subject key at most once.
        need = data["train_per_organ"] + data["dev_per_organ"]
        while len(pool) < need:
            if not any(pools.values()):
                raise ValueError(f"Too few distinct training subjects in {organ}")
            for center in order:
                if not pools[center]:
                    continue
                case = pools[center].pop()
                key = tuple(case["case_id"].split("_", 2)[:2])
                if key in used:
                    continue
                used.add(key)
                pool.append(case)
                if len(pool) == need:
                    break
        rng.shuffle(pool)
        chosen.extend(
            ("dev" if i < data["dev_per_organ"] else "train", c)
            for i, c in enumerate(pool)
        )
    return chosen


def subject_id(key):
    return tuple(key.split("_")[:2])


def split(cfg, prior, all_cases):
    held = {
        subject_id(c["case_id"]) for c in all_cases if c["dataset_group"] != "train"
    }
    train = {c["case_id"]: c for c in all_cases if c["dataset_group"] == "train"}
    blocked = sorted(k for k in train if subject_id(k) in held)
    groups = defaultdict(list)
    for k in sorted(train):
        if subject_id(k) not in held:
            groups[subject_id(k)].append(k)
    # Freeze assignments by subject. Minimise absolute deviations from proportional
    # centre and organ quotas, with deterministic tie breaking inside each group.
    n = len(groups)
    sizes = np.array([len(g) for g in groups.values()])

    def strata(k):
        centre, _, organ, *_ = k.split("_")
        return centre, organ

    rows = defaultdict(lambda: np.zeros(n))
    for j, keys in enumerate(groups.values()):
        for k in keys:
            for label in strata(k):
                rows[label][j] += 1
    A = np.array(list(rows.values()))
    m = len(A)
    target = round(len(train) * 0.20) - len(blocked)
    goals = A.sum(axis=1) * target / sizes.sum()
    low = np.zeros(n + m)
    high = np.r_[np.ones(n), np.full(m, np.inf)]
    index = {s: i for i, s in enumerate(groups)}
    for role, k in prior:
        j = index[subject_id(k)]
        low[j] = high[j] = int(role == "dev")
    diff = np.block([[A, -np.eye(m)], [-A, -np.eye(m)]])
    sol = milp(
        np.r_[np.random.default_rng(cfg["seed"]).random(n) * 1e-5, np.ones(m)],
        integrality=np.r_[np.ones(n), np.zeros(m)],
        bounds=Bounds(low, high),
        constraints=[
            LinearConstraint(np.r_[sizes, np.zeros(m)], target, target),
            LinearConstraint(diff, -np.inf, np.r_[goals, -goals]),
        ],
        options={"mip_rel_gap": 0.00001},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    dev = {s for s, j in index.items() if sol.x[j] > 0.5}
    roles = {
        k: (
            "monitor"
            if subject_id(k) in held
            else "dev"
            if subject_id(k) in dev
            else "train"
        )
        for k in train
    }
    if Counter(roles.values()) != {"train": 555, "dev": 91, "monitor": 48} or any(
        roles[k] != r for r, k in prior
    ):
        raise ValueError("Inventory or pilot split changed")
    pairs = [
        ("train" if roles[k] == "train" else "dev", train[k]) for k in sorted(train)
    ]
    return pairs, blocked, roles


def reduced_cohort(cfg, cases):
    """Rebuild the same allocations from metadata, even with no previous pilot folder."""
    selected, _ = subset(cfg, select_cases(cfg, cases), cases)
    pairs = train_only(selected)
    roles = {case["case_id"]: role for role, case in pairs}
    if cfg["profile"] == "scale":
        pairs, _, roles = split(cfg, [(v, k) for k, v in roles.items()], cases)
    if (
        Counter(roles.values()) != cfg["role_counts"]
        or hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()
        != cfg["roles_sha256"]
    ):
        raise ValueError("Reconstructed split disagrees with the original experiment")
    return pairs, roles
