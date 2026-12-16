"""Run the preselected head inside stage 8 with the original B8F solver."""
from pathlib import Path
import time
import torch
from pilot import Pilot, ROOT, GUARD, metrics, read, make_sense_ops, last_cg, write_csv, digest, sha256
from experiments.geometry.evaluate import heads, predictions, norm2, energy_ratio, Queries, dense
from model import extract_velocity
from network import Grid
from observations import add_info


def with_context(b,meta):
    dev=b["inputs"][0].device
    return add_info(dict(b),Grid.make(meta["nt"],dev),meta["ts"])["inputs"]


def correction(nets,name,meta,z,y,m,venc,f,fh):
    q=Queries(y,m,f(z),venc,meta)
    delta,_=predictions(q,nets,[name],0)
    return z+fh(dense(delta[name],y.shape))


def speed_curve(x,b):
    s=extract_velocity(x,b["venc"]).norm(dim=1)[0]
    return torch.quantile(s[:,b["roi"][0].bool()],.95,dim=1)


def evaluate_image(x,b,f):
    target=b["target"]
    ref=speed_curve(target,b)
    val=speed_curve(x,b)
    def encoding(t):
        return t[:,1:]*t[:,:1].conj()
    dphi=(encoding(x)*encoding(target).conj()).angle().abs()[0]
    mae=dphi[:,:,b["roi"][0].bool()].mean(dim=(1,2))
    y,m=b["inputs"][:2]
    return dict(**metrics(x,b),dc=energy_ratio(norm2(y-m*f(x)),norm2(y)),
                phase_mae=float(mae.mean()),phase1=float(mae[0]),phase2=float(mae[1]),phase3=float(mae[2]),
                peak_ref=float(ref.max()),peak_pred=float(val.max()),peak_abs=float((ref.max()-val.max()).abs()),
                peak_frame_abs=int((ref.argmax()-val.argmax()).abs()),
                waveform_nrmse=float((ref-val).norm()/ref.norm().clamp_min(1e-8)))


@torch.no_grad()
def run():
    winner=read(ROOT/"gate.json")["winner"]
    if winner is None:
        print("No head passed. Stop before CG.")
        return
    p=Pilot(torch.device("cuda:0"))
    nets=heads(p)
    base=p.net("velocity")
    original=p.net("teacher")
    index=p.net("index_T")
    for net in (base,index):
        assert all(torch.equal(v,original.base.state_dict()[k]) for k,v in net.base.state_dict().items())
    rows=[]
    start=time.monotonic()
    for ix,(i,j) in enumerate(p.examples("dev")):
        b=p.batch(i,j)
        meta=p.meta[i]
        y,m,c,rate=b["inputs"]
        f,fh=make_sense_ops(c,decouple_readout=True)
        cache=p.prior(i,j,b)
        v=b["venc"]
        ctx=with_context(b,meta)
        state={}
        def adjust(k,den,x,usrate):
            z=den(x,usrate=usrate)
            if k==7:
                state["z"]=z
                z=correction(nets,winner,meta,z,y,m,v,f,fh)
                state["new"]=z
            return z
        funcs={"teacher":lambda:original(y,m,c,rate)[-1],
               "index_T":lambda:index(*ctx,venc=v)[-1],
               "velocity":lambda:base(y,m,c,rate,v)[-1],
               winner:lambda:base._unroll(y,m,c,rate,v,adjust)[-1]}
        # Warm up one complete path per shape. Alternate order to reduce timing drift.
        if j==0:
            for fn in funcs.values():
                fn()
        order=list(funcs)
        for key in order[1::2]+order[0::2] if ix%2 else order:
            torch.cuda.synchronize()
            t0=time.monotonic()
            out=funcs[key]()
            torch.cuda.synchronize()
            wall=time.monotonic()-t0
            before=after=None
            if key=="velocity":
                torch.testing.assert_close(out,cache["out"],atol=0,rtol=0)
            if key==winner:
                torch.testing.assert_close(state["z"],cache["z"],atol=0,rtol=0)
                torch.testing.assert_close(out,last_cg(base,b,state["new"]),atol=0,rtol=0)
                before=energy_ratio(norm2(y-m*f(state["z"])),norm2(y))
                after=energy_ratio(norm2(y-m*f(state["new"])),norm2(y))
            rows.append(dict(window=i,method=b["method"],R=int(b["R"]),mask=digest(m),name=key,
                             **evaluate_image(out,b,f),seconds=wall,prior_dc=before,updated_prior_dc=after))
        write_csv(ROOT/"endpoints.csv",rows)
        print(i,j,"RelErr",{r["name"]:round(r["relerr"],8) for r in rows[-4:]},
              "elapsed",round(time.monotonic()-start,1),flush=True)
    GUARD.json(ROOT/"endpoints.json",dict(head=winner,n=len(rows),seconds=time.monotonic()-start,
               peak_gib=torch.cuda.max_memory_allocated()/2**30,code=sha256(Path(__file__)),
               exact_replay=True,split="quick development only",frames=6,readouts=8))


if __name__=="__main__":
    run()
