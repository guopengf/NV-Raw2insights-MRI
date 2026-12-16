"""Train only F1, F2, F3 on the immutable quick cohort and the same cached B8F priors."""
import csv
import os
from pathlib import Path
import random
import time

import torch
from pilot import Pilot, ROOT, GUARD, read, sha256, digest, atomic_save, make_sense_ops, write_csv
from f_heads import settings, HeadTraining, MeasuredQueries, build_heads, Kernel

OUT = Path(os.environ["F_OUT"]).resolve()
if OUT.parent != ROOT.parent or OUT == ROOT:
    raise ValueError("Use a separate sibling of the baseline run")
GUARD.output_root = OUT


def table(name):
    with (ROOT/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def signature(p, cfg):
    return dict(protocol=cfg, windows=p.design["windows"], teacher=p.design["teacher"],
                base=p.design["references"]["velocity"], control=sha256(ROOT/"heads/grid.pt"),
                previous_points=sha256(ROOT/"head_training.csv"),
                source={f:sha256(Path(__file__).with_name(f)) for f in (
                    "f_quick.py","f_heads.py","head.py","pilot.py")})


def verify_backbone(p):
    base, teacher = p.net("velocity"), p.net("teacher")
    assert not any(x.requires_grad for x in base.parameters())
    assert sum(x.numel() for x in base.parameters()) == 1289264
    ref = teacher.base.state_dict()
    assert len(ref) == 136 and all(torch.equal(v,ref[k]) for k,v in base.base.state_dict().items())
    return base


def train():
    GUARD.directory(OUT)
    p = Pilot(torch.device("cuda:0"))
    cfg = settings()
    assert cfg["seed"] == p.design["seed"] and cfg["quick_epochs"] == p.design["epochs"] == 10
    assert read(ROOT/"priors/complete.json")["count"] == 210
    assert read(ROOT/"head_training.json")["weights"]["grid"] == sha256(ROOT/"heads/grid.pt")
    if (OUT/"trained.json").exists():
        raise FileExistsError("Choose another F_OUT for a new run")
    bound = signature(p, cfg)
    if (OUT/"design.json").exists():
        assert read(OUT/"design.json") == bound
    GUARD.json(OUT/"design.json",bound)
    verify_backbone(p)
    before = table("head_training.csv")
    assert len(before) == 180
    learner = HeadTraining(cfg, list(cfg["models"]), p.device, 180)
    rows = []
    start = time.monotonic()
    for epoch in range(1,11):
        order = [i for i,j in p.examples("train") if j==0]
        random.Random(cfg["seed"] + epoch).shuffle(order)
        for i in order:
            old = before[len(rows)]
            b = p.batch(i,epoch-1)
            assert (int(old["window"]),int(old["epoch"]),old["mask"],float(old["R"])) == (
                i,epoch,b["method"],b["R"])
            z = p.prior(i,epoch-1,b)["z"]
            y,m,c,_ = b["inputs"]
            f,_ = make_sense_ops(c,decouple_readout=True)
            a = MeasuredQueries(y,m,f(z),b["venc"],p.meta[i],cfg)
            ids,row = learner.step(a,b["full"],len(rows)+1)
            assert digest(ids)==old["points"] and len(ids)==cfg["points_per_step"]
            rows.append(dict(epoch=epoch,window=i,pattern=b["method"],R=b["R"],point_hash=old["points"],**row))
        write_csv(OUT/"training.csv",rows)
        print("epoch",epoch,len(rows),"loss", {k:round(sum(r[k] for r in rows[-18:])/18,7)
              for k in learner.nets}, "seconds",round(time.monotonic()-start,1),flush=True)
    weights = {}
    for name,net in learner.nets.items():
        opt = learner.opt[name].state
        assert sum(s["exp_avg"].numel() for s in opt.values())==4448
        assert all(int(s["step"])==180 for s in opt.values())
        dest = OUT/(name+".pt")
        atomic_save(dict(name=name,model=net.state_dict(),step=180,config=cfg,base=bound["base"]),dest)
        weights[name]=sha256(dest)
    assert signature(p,cfg)==bound
    GUARD.json(OUT/"trained.json",dict(weights=weights,steps=180,parameters=4448,
               matched_points=180,unchanged_teacher_tensors=136,base_frozen=1289264,
               peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start))


def load_heads(p):
    cfg = settings()
    assert read(OUT/"design.json")==signature(p,cfg)
    completed = read(OUT/"trained.json")
    models = build_heads(cfg,list(cfg["models"]),p.device)
    for name,net in models.items():
        path = OUT/(name+".pt")
        assert sha256(path)==completed["weights"][name]
        state = torch.load(path,map_location=p.device,weights_only=True)
        assert state["step"]==180 and state["base"]==p.design["references"]["velocity"]
        net.load_state_dict(state["model"])
    path = ROOT/"heads/grid.pt"
    assert sha256(path)==read(ROOT/"head_training.json")["weights"]["grid"]
    control = Kernel("grid").to(p.device)
    control.load_state_dict(torch.load(path,map_location=p.device,weights_only=True)["model"])
    models["grid"] = control
    cfg["models"]["grid"]=dict(kernel="grid",support="fixed")
    return cfg, {k:net.eval().requires_grad_(False) for k,net in models.items()}


if __name__=="__main__":
    train()
