"""Inspect temporal D on the existing Gaussian development schedule. No fitting here."""
from statistics import mean,median
from pathlib import Path
import time
import torch
from pilot import Pilot, ROOT, GUARD, read, sha256, metrics, write_csv
from network import Grid
from observations import add_info


def kernels(p,model,label):
    rows=[]
    # Separate the unnormalized depthwise MLP weights from quadrature/edge effects.
    for nt in p.design["train_T"]:
        grid=Grid.make(nt,p.device)
        ids=torch.arange(6,device=p.device)
        saved=[]
        layer=model.kernel("D")
        hook=layer.mlp.register_forward_hook(lambda _,inp,out:saved.append(out.detach()))
        weights=layer(grid,ids,ids,radius=2,difference=True)
        hook.remove()
        vals=saved[0].cpu()
        w=weights.cpu()
        assert w.sum(-1).abs().max()<1e-5
        for lag in (-2,-1,1,2):
            for channel,value in enumerate(vals[2,2+lag].tolist()):
                rows.append(dict(name=label,T=nt,lag=lag,channel=channel,raw=value,
                                 effective=float(w[channel,2,2+lag])))
    ranges=[]
    for ch in range(16):
        subset=[r for r in rows if r["channel"]==ch]
        v=[x["raw"] for x in subset]
        span=[max(l)-min(l) for t in p.design["train_T"]
              for l in [[x["raw"] for x in subset if x["T"]==t]]]
        ranges.append(dict(name=label,channel=ch,minimum=min(v),maximum=max(v),
                           span=max(v)-min(v),mean_lag_span=mean(span)))
    return rows,ranges


def rms(x):
    return x.float().square().mean().sqrt()


@torch.no_grad()
def diagnose():
    start=time.monotonic()
    p=Pilot(torch.device("cuda:0"))
    teacher=p.net("teacher")
    raw,spans,energy=[],[],[]
    summaries={}
    for key in ("index","index_T","inr","index_T_std","inr_T_std"):
        path=(ROOT if key.endswith("_std") else p.old)/key
        ck=read(path/"freeze_check.json")
        assert ck["unchanged"] and ck["weights"]==sha256(path/"last.pt")
        assert ck["teacher"]==p.design["teacher"] and ck["fixed_tensors"]==136
        assert ck["step"]==180 and ck["trained"]==9904 and ck["optimizer_tensors"]==16
        dev=read(path/"epoch_10.json")["dev"]
        net=p.net(key)
        assert all(torch.equal(v,teacher.base.state_dict()[k]) for k,v in net.base.state_dict().items())
        vals,ranges=kernels(p,net,key)
        raw.extend(vals)
        spans.extend(ranges)
        for i,j in p.examples("dev"):
            if j>=3:
                continue
            b=p.batch(i,j)
            h,d={},{}
            hooks=[]
            for k in net.stages:
                def pre(module,args,k=k):
                    h[k]=rms(args[0])
                def post(module,args,out,k=k):
                    d[k]=rms(out)
                hooks.append(net.down[str(k)].register_forward_pre_hook(pre))
                hooks.append(net.up[str(k)].register_forward_hook(post))
            meta=p.meta[i]
            add_info(b,Grid.make(meta["nt"],p.device),meta["ts"])
            result=net(*b["inputs"],venc=b["venc"])[-1]
            scores=metrics(result,b)
            ref,=[x for x in dev if x["id"]==p.records[i]["id"] and x["R"]==b["R"]]
            assert all(abs(scores[f]-ref[f])<1e-5 for f in scores), (scores,ref)
            for hook in hooks:
                hook.remove()
            assert set(h)==set(d)=={4,5,6,7}
            for k in net.stages:
                energy.append(dict(name=key,window=i,R=int(b["R"]),stage=k+1,
                                   h=float(h[k]),d=float(d[k]),rms_ratio=float(d[k]/h[k]),**scores))
        ratios=[mean(r["rms_ratio"] for r in energy if r["name"]==key and r["stage"]==s)
                for s in (5,6,7,8)]
        summaries[key]=dict(median_span=median(r["span"] for r in ranges),
                            median_lag_span=median(r["mean_lag_span"] for r in ranges),
                            ratios=ratios,unchanged=ck["unchanged"],
                            relerr=mean(x["relerr"] for x in dev),angle=mean(x["ang_deg"] for x in dev),
                            nrmse=mean(x["nrmse"] for x in dev))
        write_csv(ROOT/"d_kernel.csv",raw)
        write_csv(ROOT/"d_ranges.csv",spans)
        write_csv(ROOT/"d_rms.csv",energy)
        print(key,summaries[key],"elapsed",round(time.monotonic()-start,1),flush=True)
    GUARD.json(ROOT/"d_diagnostics.json",dict(models=summaries,seconds=time.monotonic()-start,
               peak_gib=torch.cuda.max_memory_allocated()/2**30,code=sha256(Path(__file__))))


if __name__=="__main__":
    diagnose()
