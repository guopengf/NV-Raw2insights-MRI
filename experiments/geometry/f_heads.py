"""F1/F2/F3 share an encoding-difference objective and a fixed B8F reconstruction."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

if __package__:
    from .head import Queries, Kernel, flat, dense
else:
    from head import Queries, Kernel, flat, dense

CONFIG = Path(__file__).resolve().parents[2] / "configs/temporal/frozen_heads.json"


def settings():
    return json.loads(CONFIG.read_text())


def nearest_table(mask, nt, spec):
    """Indices into the flattened T,Z,Y mask, shared by all readouts, coils and encodings.

    Distances are in units of one step at a reference resolution. Only acquired
    sites within the open temporal window are admitted. No labels or predicted
    values are used to find support.
    """
    m = mask.detach().cpu().numpy().astype(bool, copy=False)
    t, z, y = m.shape
    k, radius = spec["k"], spec["max_lag"]
    if k < 1 or radius < 0 or nt < t:
        raise ValueError("Invalid neighbor settings")
    scale = np.asarray(spec["reference_grid"], dtype=np.float64) / [nt, z, y]
    dest = np.full((t*z*y, k), -1, dtype=np.int64)
    measured = np.argwhere(m)
    for j in range(t):
        sources = measured[np.abs(measured[:, 0] - j) <= radius]
        if not len(sources):
            continue
        miss = np.argwhere(~m[j])
        q = np.column_stack((np.full(len(miss), j), miss))
        if not len(q):
            continue
        n = min(len(sources), k)
        tree = cKDTree(sources * scale)
        _, order = tree.query(q * scale, k=n, workers=1)
        rows = np.ravel_multi_index(q.T, m.shape)
        neighbors = np.ravel_multi_index(sources.T, m.shape)
        dest[rows, :n] = neighbors[order.reshape(len(q), n)]
    return torch.from_numpy(dest).to(mask.device)


class MeasuredQueries(Queries):
    def __init__(self, y, mask, k, venc, meta, cfg):
        super().__init__(y, mask, k, venc, meta, cfg["low_radius"])
        self.spec = cfg["nearest"]
        self.table = None

    def nearest(self, ids):
        if self.table is None:
            self.table = nearest_table(self.m, self.nt, self.spec)
        p = ids // self.x
        neighbors = self.table[p]
        valid = neighbors >= 0
        count = valid.sum(-1)
        row, col = valid.nonzero(as_tuple=True)
        if not len(row):
            return count, None
        src, dst = neighbors[row, col], p[row]
        area = self.z * self.h
        lag = src // area - dst // area
        dz = src // self.h % self.z - dst // self.h % self.z
        dy = src % self.h - dst % self.h
        novel = ~self.m.flatten()[dst // area * area + src % area]
        q = src * self.x + ids[row] % self.x
        # Arbitrary offsets have no integer embedding. F3 always uses the coordinate MLP.
        return self.edge_features(ids, count, row, q, None, lag, dz, dy, novel)


def residual_loss(target, prediction, weights, cfg):
    """Normalize each term by its own weighted target power, excluding empty terms."""
    def term(e, t):
        def energy(x):
            return (x.abs().square().sum((1, 2)) * weights).sum()
        den = energy(t)
        return torch.where(den > 1e-12, energy(e) / den.clamp_min(1e-12), den * 0)

    def difference(x):
        return x[:, 1:] - x[:, :1]

    err = target - prediction
    main = term(err, target)
    direction = term(difference(err), difference(target))
    loss = cfg["loss"]
    return loss["complex"] * main + loss["encoding_difference"] * direction, main, direction


def build_heads(cfg, labels, device):
    if not labels or len(set(labels)) != len(labels) or not set(labels) <= set(cfg["models"]):
        raise ValueError("Choose distinct heads from F1, F2, F3")
    result = {}
    for name in labels:
        spec = cfg["models"][name]
        if spec["support"] == "nearest" and spec["kernel"] != "coord":
            raise ValueError("Variable offsets need a coordinate kernel")
        torch.manual_seed(cfg["seed"])
        net = Kernel(spec["kernel"]).to(device)
        if sum(p.numel() for p in net.parameters()) != 4448:
            raise RuntimeError("Unexpected head size")
        result[name] = net
    return result


class HeadTraining:
    def __init__(self, cfg, labels, device, steps):
        self.cfg = cfg
        self.nets = build_heads(cfg, labels, device)
        opts = cfg["optimizer"]
        self.opt = {k: torch.optim.AdamW(m.parameters(), lr=opts["lr"],
                                        weight_decay=opts["weight_decay"])
                    for k, m in self.nets.items()}
        self.sched = {k: torch.optim.lr_scheduler.CosineAnnealingLR(o, steps, eta_min=opts["eta_min"])
                      for k, o in self.opt.items()}

    def step(self, a, full, step):
        ids, w = a.sample(self.cfg["points_per_step"], self.cfg["seed"] + step)
        if not len(ids):
            raise ValueError("No missing targets in this window")
        truth = flat(full)[ids] - a.k[ids]
        if not torch.isfinite(truth).all():
            raise ValueError("Invalid normalized target")
        row = {"step": step, "points": len(ids), "lr": next(iter(self.opt.values())).param_groups[0]["lr"]}
        support = {}
        for name, model in self.nets.items():
            kind = self.cfg["models"][name]["support"]
            if kind not in support:
                support[kind] = a.nearest(ids) if kind == "nearest" else a.gather(ids)
            edges = support[kind]
            delta = model(edges, like=truth)
            if step == 1 and torch.count_nonzero(delta):
                raise ValueError("The initial head must be zero")
            loss, raw, diff = residual_loss(truth, delta, w, self.cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            opt = self.opt[name]
            opt.zero_grad(set_to_none=True)
            if edges[1] is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg["optimizer"]["clip"],
                                               error_if_nonfinite=True)
            opt.step()
            self.sched[name].step()
            row.update({name: loss.item(), name+"_raw": raw.item(), name+"_diff": diff.item(),
                        name+"_support": (edges[0] > 0).float().mean().item()})
        return ids, row


@torch.no_grad()
def predict_delta(a, model, name, cfg):
    output = torch.zeros_like(a.k)
    use_nearest = cfg["models"][name]["support"] == "nearest"
    for ids in a.ids.split(cfg["chunk"]):
        edges = a.nearest(ids) if use_nearest else a.gather(ids)
        output[ids] = model(edges, like=a.k[ids])
    return output


def prior_callback(capture):
    def emit(stage, den, x, rate):
        z = den(x, usrate=rate)
        if stage == 7:
            capture["z"] = z
        return z
    return emit
