"""Single synchronized training pass over the three geometry heads."""
import random
import time
from pathlib import Path
import torch
from pilot import Pilot, ROOT, GUARD, atomic_save, digest, write_csv, sha256, make_sense_ops, read
from head import Queries, Kernel, flat


def setup(plan,device):
    models={}
    for key in plan["heads"]:
        torch.manual_seed(plan["seed"])
        models[key]=Kernel(key).to(device)
    n={k:sum(p.numel() for p in m.parameters()) for k,m in models.items()}
    assert len(set(n.values()))==1
    print("Trainable parameters",n)
    return models,n


def train():
    start=time.monotonic()
    p=Pilot(torch.device("cuda:0"))
    assert read(ROOT/"priors/complete.json")["count"]==210
    plan=p.design
    models,n=setup(plan,p.device)
    steps=plan["epochs"]*18
    optim={k:torch.optim.AdamW(m.parameters(),lr=plan["lr"],weight_decay=.01)
           for k,m in models.items()}
    sched={k:torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=plan["eta_min"])
           for k,opt in optim.items()}
    sources={f:sha256(Path(__file__).with_name(f)) for f in ("train.py","pilot.py","head.py")}
    rows=[]
    for epoch in range(1,plan["epochs"]+1):
        order=[i for i,j in p.examples("train") if j==0]
        random.Random(plan["seed"]+epoch).shuffle(order)
        for i in order:
            step=len(rows)+1
            b=p.batch(i,epoch-1)
            z=p.prior(i,epoch-1,b)["z"]
            y,mask,coils,rate=b["inputs"]
            f,_=make_sense_ops(coils,decouple_readout=True)
            a=Queries(y,mask,f(z),b["venc"],p.meta[i],plan["low_radius"])
            ids,weight=a.sample(plan["points_per_step"],plan["seed"]+step)
            target=flat(b["full"])[ids]-a.k[ids]
            assert torch.isfinite(target).all() and len(ids)==plan["points_per_step"]
            def energy(x):
                return (x.abs().square().sum((1,2))*weight).sum()
            denom=energy(target)
            assert denom>1e-10
            row=dict(epoch=epoch,step=step,window=i,mask=b["method"],R=b["R"],
                     points=digest(ids),lr=optim["grid"].param_groups[0]["lr"])
            cross=a.gather(ids)
            for key,model in models.items():
                edges=a.gather(ids,same=True) if key=="same" else cross
                assert edges[1] is not None
                delta=model(edges)
                if step==1:
                    assert torch.count_nonzero(delta)==0
                loss=energy(target-delta)/denom
                optim[key].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optim[key].step()
                sched[key].step()
                row[key]=loss.item()
            rows.append(row)
        write_csv(ROOT/"head_training.csv",rows)
        print(epoch,len(rows),{k:round(sum(r[k] for r in rows[-18:])/18,7) for k in models},
              "elapsed",round(time.monotonic()-start,1),flush=True)
    assert len(rows)==steps
    GUARD.directory(ROOT/"heads")
    checks={}
    for k,m in models.items():
        path=ROOT/"heads"/(k+".pt")
        assert all(int(v["step"])==steps for v in optim[k].state.values())
        atomic_save(dict(model=m.state_dict(),kind=k,step=steps,epoch=epoch),path)
        checks[k]=sha256(path)
    GUARD.json(ROOT/"head_training.json",
               dict(only_heads=True,source=sources,design=sha256(ROOT/"design.json"),
                    step=steps,params=n,base=plan["references"]["velocity"],weights=checks,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start))


if __name__=="__main__":
    train()
