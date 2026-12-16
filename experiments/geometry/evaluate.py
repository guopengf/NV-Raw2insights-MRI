"""Evaluate all missing samples on the fixed development windows. No CG selection by image metrics."""
from pathlib import Path
from statistics import mean
import time
import torch
from pilot import Pilot, ROOT, GUARD, make_sense_ops, read, sha256, write_csv, digest
from head import Queries, Kernel, flat, dense

CHUNK=16384
METHODS=("same","grid","coord","shuffle")


def heads(p):
    check=read(ROOT/"head_training.json")
    assert check["design"]==sha256(ROOT/"design.json") and check["step"]==180
    for f,sha in check["source"].items():
        assert sha==sha256(Path(__file__).with_name(f))
    nets={}
    for k in p.design["heads"]:
        path=ROOT/"heads"/(k+".pt")
        assert sha256(path)==check["weights"][k]
        ck=torch.load(path,map_location=p.device,weights_only=True)
        assert ck["kind"]==k and ck["step"]==180
        m=Kernel(k).to(p.device).eval().requires_grad_(False)
        m.load_state_dict(ck["model"],strict=True)
        nets[k]=m
    return nets


def norm2(x):
    # Double reduction makes small improvements visible even when the energies are large.
    return torch.view_as_real(x).square().sum(dtype=torch.float64)


def diff(x):
    return x[:,1:]-x[:,:1]


def energy_ratio(v,u):
    return float(v/u) if u>1e-12 else None


def gain(v,u):
    return float(1-v/u) if u>1e-12 else None


def predictions(a,nets,which,seed):
    out={k:torch.zeros_like(a.k) for k in which}
    support={k:[] for k in which}
    for chunk,ids in enumerate(a.ids.split(CHUNK)):
        cross=None
        for k in which:
            if k=="same":
                edges=a.gather(ids,True)
            else:
                if cross is None:
                    cross=a.gather(ids)
                edges=cross
            model=nets["coord" if k=="shuffle" else k]
            out[k][ids]=model(edges,seed+chunk if k=="shuffle" else None,like=a.k[ids])
            support[k].append(edges[0])
    return out,{k:torch.cat(v) for k,v in support.items()}


def check_invariants(nets,a,b,z,meta,f,fh):
    from pilot import last_cg
    # A true zero head, empty support, ignored missing data, matched coil/map permutation.
    y,mask,coils,_=b["inputs"]
    ids=a.ids[::max(1,len(a.ids)//8192)]
    perm=torch.arange(y.shape[2]-1,-1,-1,device=y.device)
    fp,fhp=make_sense_ops(coils[:,perm],decouple_readout=True)
    yp=y[:,:,perm].masked_fill(~mask.bool(),complex(float("nan"),0))
    ap=Queries(yp,mask,fp(z),b["venc"],meta)
    errs={}
    for k,model in nets.items():
        e=a.gather(ids,k=="same")
        at_zero=Kernel(k).to(y.device)(e,like=a.k[ids])
        assert torch.count_nonzero(at_zero)==0
        d=model(e,like=a.k[ids])
        dp=model(ap.gather(ids,k=="same"),like=ap.k[ids])
        torch.testing.assert_close(d[...,perm],dp,atol=2e-6,rtol=1e-4)
        assert torch.count_nonzero(d[e[0]==0])==0 and torch.isfinite(dp).all()
        one=torch.zeros_like(a.k)
        one[ids]=d
        projected=fh(dense(one,y.shape))
        one[ids]=dp
        paired=fhp(dense(one,y.shape))
        torch.testing.assert_close(paired,projected,atol=2e-6,rtol=1e-4)
        errs[k]=dict(max_coil_error=float((d[...,perm]-dp).abs().max()),
                     max_adjoint_error=float((paired-projected).abs().max()),zero=True)
    return errs


def score(p,nets,i,j,verify):
    b=p.batch(i,j)
    z=p.prior(i,j,b)["z"]
    y,m,c,_=b["inputs"]
    f,fh=make_sense_ops(c,decouple_readout=True)
    k=f(z)
    a=Queries(y,m,k,b["venc"],p.meta[i],p.design["low_radius"])
    if verify:
        check=check_invariants(nets,a,b,z,p.meta[i],f,fh)
        GUARD.json(ROOT/"head_checks.json",check)
    ids,low=a.ids,a.low
    out,sup=predictions(a,nets,METHODS,2026+100000*i+1000*j)
    assert torch.equal(sup["grid"],sup["coord"]) and torch.equal(sup["shuffle"],sup["coord"])
    full=b["full"]
    target=(1-m)*(full-k)
    t=flat(target)[ids]
    den=norm2(t)
    lo,hi=norm2(t[low]),norm2(t[~low])
    proj,ediff=norm2(fh(target)),norm2(diff(t))
    common=dict(window=i,method=b["method"],R=int(b["R"]),mask=digest(m),n=len(ids),
                measured_frac=float(a.rate),residual_power=float(den),adjoint_power=float(proj),
                low_frac=energy_ratio(lo,den),meas_ratio=energy_ratio(norm2(y-m*k),norm2(y)),
                missing_ratio=energy_ratio(den,norm2((1-m)*full)),
                sense_floor=energy_ratio(norm2(full-f(fh(full))),norm2(full)))
    rows=[]
    for key in METHODS:
        d=out[key]
        assert torch.isfinite(d).all()
        delta=dense(d,y.shape)
        assert torch.count_nonzero(m*delta)==0
        err=t-d[ids]
        active=sup[key]>0
        assert torch.count_nonzero(err[~active]-t[~active])==0
        rows.append(dict(**common,head=key,coverage=float(active.float().mean()),
                         G=gain(norm2(err),den),Glow=gain(norm2(err[low]),lo),
                         Ghigh=gain(norm2(err[~low]),hi),Gdiff=gain(norm2(diff(err)),ediff),
                         Gadj=gain(norm2(fh(target-delta)),proj),
                         delta_ratio=energy_ratio(norm2(d),den)))
    return rows


def aggregate(rows,method,head):
    samples=[r for r in rows if r["method"]==method and r["head"]==head]
    scans=sorted(set(x["window"] for x in samples))
    assert len(samples)==15 and len(scans)==5
    groups=[[x for x in samples if x["window"]==i] for i in scans]
    for group in groups:
        assert {x["R"] for x in group}=={30,40,50}
    summary=dict(method=method,head=head)
    for key in ("G","Glow","Ghigh","Gdiff","Gadj","coverage","meas_ratio","missing_ratio","sense_floor"):
        vals=[mean(x[key] for x in group) if all(x[key] is not None for x in group) else None
              for group in groups]
        summary[key]=mean(vals) if None not in vals else None
        if key=="G":
            summary["positive"]=sum(v is not None and v>0 for v in vals)
            summary["per_scan"]=dict(zip(map(str,scans),vals))
    return summary


def decide(stats,plan):
    rule=plan["decision"]
    passed=[x for x in stats if x["method"]=="gaussian" and x["head"] in plan["heads"]
            and x["G"] is not None and x["G"]>rule["min_G"]
            and x["positive"]>=rule["positive_scans"] and x["Gadj"] is not None and x["Gadj"]>0]
    if not passed:
        return None
    best=max(x["G"] for x in passed)
    return next(k for k in plan["heads"] for x in passed if k==x["head"] and best-x["G"]<=rule["simple_tie"])


@torch.no_grad()
def evaluate():
    p=Pilot(torch.device("cuda:0"))
    nets=heads(p)
    start=time.monotonic()
    rows=[]
    for ix,(i,j) in enumerate(p.examples("dev")):
        results=score(p,nets,i,j,ix==0)
        rows.extend(results)
        write_csv(ROOT/"geometry.csv",rows)
        print(i,j,"G",{r["head"]:round(r["G"],7) for r in results if r["G"] is not None},
              "elapsed",round(time.monotonic()-start,1),flush=True)
    stats=[aggregate(rows,method,head) for method in p.design["dev_methods"] for head in METHODS]
    winner=decide(stats,p.design)
    GUARD.json(ROOT/"gate.json",dict(winner=winner,stats=stats,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                                   seconds=time.monotonic()-start,code=sha256(Path(__file__))))
    print("Carry into last CG:",winner,flush=True)


if __name__=="__main__":
    evaluate()
