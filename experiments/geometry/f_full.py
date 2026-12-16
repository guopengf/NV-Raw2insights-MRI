"""Full Train stage 2. Replay a frozen B8F checkpoint, then fit only selected residual heads."""
import json
import math
import os
from pathlib import Path
import time

import torch
from workflow import parser, compute_device, freeze, provenance
from windows import GUARD, atomic_save, sha256, read_params, shape_for
from trainer import locked
from setup_run import CONFIG, setup, windows_for
from scripts.temporal_full import full_budget
from transfer import construct, options
from observations import Reader, verify_encoding
from model import make_sense_ops
from f_heads import HeadTraining, settings, MeasuredQueries, build_heads, prior_callback
from f_model import FrozenFlow


def scan_meta(case):
    if case["dataset_group"] != "train":
        raise ValueError("Only Train metadata are valid for fitting")
    meta = read_params(case["files"]["params.csv"])
    shape = shape_for(case)
    verify_encoding(meta)
    fov = list(map(float, meta["FOV"].split(";")))
    spacing = list(map(float, meta["resolution"].split(";")))
    if (list(map(int, meta["matrix_size"].split(";"))) != shape or len(fov) != 3 or len(spacing) != 3
            or any(not (step > 0 and length > 0 and math.isclose(step*n, length, rel_tol=.02, abs_tol=1))
                   for length, step, n in zip(fov, spacing, reversed(shape[-3:])))):
        raise ValueError("FOV, spacing and matrix size are inconsistent")
    return dict(nt=shape[1], fov=fov)


def load_base(cfg, device, teacher, source, manifest):
    """Require the completed frozen velocity run, including the original teacher identity."""
    src = source.parent
    spec = json.loads((src.parent/"run.json").read_text())
    done = json.loads((src/"done.json").read_text())
    chk = torch.load(source,map_location="cpu",weights_only=True)
    old = spec["config"]
    expected = {"run": sha256(src.parent/"run.json")}
    if not (old["profile"] == "full" and old["training"].get("freeze_backbone")
            and spec["manifest"] == manifest and spec["teacher_sha256"] == sha256(teacher)
            and done["signature"] == chk["signature"] == expected and done["parameters"] == 32
            and chk["experiment"] == "velocity" and chk["step"] == done["steps"]
            and chk["epoch"] == done["epoch"] == old["training"]["epochs"] and not chk["partial"]):
        raise ValueError("Expected a completed frozen full velocity/last.pt with the same teacher")
    base, model_config, count = construct(cfg,"velocity",device,teacher=teacher)
    frozen = base.base.state_dict()
    if count != 32 or len(frozen) != 136:
        raise ValueError("Unexpected velocity expansion or FlowMoDL tensor count")
    for k,v in frozen.items():
        if not torch.equal(chk["model"]["base."+k],v.cpu()):
            raise ValueError("The base checkpoint has modified FlowMoDL weights")
    if any(not torch.isfinite(v).all() for v in chk["model"].values()):
        raise ValueError("Nonfinite B8F state")
    if chk["model_config"] != model_config:
        raise ValueError("Use the same solver settings and precision as the velocity checkpoint")
    base.load_state_dict(chk["model"],strict=True)
    return base.eval().requires_grad_(False), model_config


def resume(path, learner, sig, total):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["signature"] != sig or not 0 <= ck["step"] <= total or set(ck["heads"]) != set(learner.nets):
        raise ValueError("Incompatible F checkpoint")
    for name,net in learner.nets.items():
        state = ck["heads"][name]
        net.load_state_dict(state["model"])
        learner.opt[name].load_state_dict(state["optimizer"])
        learner.sched[name].load_state_dict(state["scheduler"])
        if learner.sched[name].last_epoch != ck["step"]:
            raise ValueError("Scheduler/step mismatch")
    return ck["step"],ck["sums"]


def save(path,learner,sig,step,sums):
    heads = {name:dict(model=net.state_dict(),optimizer=learner.opt[name].state_dict(),
                       scheduler=learner.sched[name].state_dict())
             for name,net in learner.nets.items()}
    atomic_save(dict(signature=sig,step=step,sums=sums,heads=heads),path)


@torch.no_grad()
def queries(base,b,meta,design):
    y,m,c,rate = b["inputs"]
    f,_ = make_sense_ops(c,decouple_readout=True)
    state = {}
    base._unroll(y,m,c,rate,b["venc"],prior_callback(state))
    return MeasuredQueries(y,m,f(state["z"]),b["venc"],meta,design)


def train(args,cfg,root,pairs,design,budget,device,base,model_config,sig,group):
    learner = HeadTraining(design,args.only,device,budget*args.epochs)
    reader = Reader(cfg,root,pairs,options(cfg,"velocity"),device,{})
    metadata = {c["case_id"]:scan_meta(c) for c in group}
    last = root/"last.pt"
    if last.is_file() != args.resume:
        raise ValueError("Use --resume only for an existing run, otherwise select a new --name")
    step,sums = 0,{}
    if args.resume:
        step,sums = resume(last,learner,sig,budget*args.epochs)
    if any(p.requires_grad for p in base.parameters()):
        raise ValueError("The B8F base must be entirely frozen")
    reference = {k:v.detach().cpu().clone() for k,v in base.state_dict().items()}
    start = time.monotonic()
    for epoch in range(1+step//budget,args.epochs+1):
        batches = reader.train_batches(group,cfg["seed"],epoch,step%budget,True)
        for key,b in batches:
            a = queries(base,b,metadata[key],design)
            _,log = learner.step(a,b["full"],step+1)
            step += 1
            for k,v in log.items():
                if k not in ("step","lr","points"):
                    sums[k] = sums.get(k,0.)+v
            if step==1 or step%cfg["training"]["log_every"]==0:
                print("epoch",epoch,"step",step,"R",round(b["R"],3),b["method"],
                      {k:round(log[k],7) for k in args.only},"seconds",round(time.monotonic()-start,1),
                      flush=True)
            del a,b
            if step%budget and (step%args.save_every==0 or step==args.pause_step):
                save(last,learner,sig,step,sums)
                GUARD.json(root/"status.json",dict(step=step,epoch=epoch,state="saved"))
                if step==args.pause_step:
                    return
        if step != budget*epoch:
            raise RuntimeError("Incomplete training epoch")
        if not all(torch.equal(t.cpu(),reference[k]) for k,t in base.state_dict().items()):
            raise RuntimeError("Frozen backbone or CG parameter changed")
        GUARD.json(root/f"epoch_{epoch:02d}.json",dict(step=step,epoch=epoch,
                   mean={k:v/budget for k,v in sums.items()},base_unchanged=True))
        sums = {}
        save(last,learner,sig,step,sums)
        if args.pause_step == step and step < budget*args.epochs:
            return
    for name,model in learner.nets.items():
        bundle = FrozenFlow(base,model,name,design)
        atomic_save(bundle.export(model_config,step),root/(name+".pt"))
    GUARD.json(root/"status.json",dict(state="complete",step=step,models=args.only,
                                      parameters_per_head=4448,base_unchanged=True))


def main():
    os.umask(0o077)
    design = settings()
    p = parser(__doc__)
    p.allow_abbrev = False
    p.set_defaults(action="train",profile="full",name="frozen_heads_full",scratch=False,
                   config=CONFIG/"experiments.json",workers=1)
    p.add_argument("--teacher",type=Path,default=os.getenv("FLOW_TEACHER"))
    p.add_argument("--base",type=Path,help="Completed full frozen velocity/last.pt")
    p.add_argument("--epochs",type=int,default=design["full_epochs"])
    p.add_argument("--x-slices",type=int,default=8)
    p.add_argument("--fp32",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--pause-step",type=int)
    p.add_argument("--save-every",type=int,default=100)
    args = p.parse_args()
    if not args.only or args.save_every<1:
        p.error("Specify --only F1, F2 and/or F3 and a positive save interval")
    build_heads(design,args.only,torch.device("cpu"))
    cfg,_,root,pairs = setup(args)
    cfg["training"]["freeze_backbone"] = True
    if cfg["seed"] != design["seed"]:
        raise ValueError("Mismatched sampling and model seeds")
    budget = full_budget(cfg,pairs)
    if args.pause_step is not None and not 1<=args.pause_step<=budget*args.epochs:
        p.error("Pause step outside the selected budget")
    print("FULL frozen B8F",len(pairs),"Train scans",budget,"steps per epoch",args.epochs,
          "epochs",args.only,"4448 parameters each, gaussian/pr4d/pseudo/uih continuous R10-50")
    if args.plan:
        return
    if not args.base or not args.teacher:
        p.error("Provide --base and FLOW_TEACHER or --teacher")
    device = compute_device(args.device)
    spec = provenance(cfg,args)
    base,model_config = load_base(cfg,device,args.teacher,args.base,spec["manifest"])
    sources = [*Path(__file__).parent.glob("f_*.py"),Path(__file__).with_name("head.py"),
               *Path(__file__).parents[1].joinpath("temporal").glob("*.py"),
               Path(__file__).parents[2]/"scripts/temporal_full.py"]
    spec.update(design=design,only=args.only,base=sha256(args.base),teacher=sha256(args.teacher),
                model_config=model_config,
                head_sources={x.name:sha256(x) for x in sources if not x.name.startswith("test_")})
    group = windows_for(cfg,args,root,pairs)["train"]
    sig = freeze(root,spec)
    with locked(root):
        train(args,cfg,root,pairs,design,budget,device,base,model_config,sig,group)


if __name__=="__main__":
    main()
