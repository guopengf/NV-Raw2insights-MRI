"""Offline residual and paired last-CG scores for the F1/F2/F3 experiment."""
from pathlib import Path
import time

import torch
from f_quick import OUT, load_heads, verify_backbone, table
from pilot import Pilot, GUARD, make_sense_ops, write_csv, digest, last_cg, sha256
from f_heads import MeasuredQueries, predict_delta, dense, flat, prior_callback
from endpoints import evaluate_image
from experiments.geometry.evaluate import norm2, gain, diff


@torch.no_grad()
def run():
    p = Pilot(torch.device("cuda:0"))
    cfg,nets = load_heads(p)
    base = verify_backbone(p)
    refs = {(int(r["window"]),r["method"],int(r["R"]),r["name"]):r for r in table("endpoints.csv")}
    offline = {(int(r["window"]),r["method"],int(r["R"])):r for r in table("geometry.csv") if r["head"]=="grid"}
    rows = []
    start = time.monotonic()
    for i,j in p.examples("dev"):
        b = p.batch(i,j)
        cached = p.prior(i,j,b)
        z = cached["z"]
        y,m,c,rate = b["inputs"]
        f,fh = make_sense_ops(c,decouple_readout=True)
        a = MeasuredQueries(y,m,f(z),b["venc"],p.meta[i],cfg)
        tags = dict(window=i,method=b["method"],R=int(b["R"]),mask=digest(m))
        key = (i,b["method"],int(b["R"]))
        t = flat(b["full"])[a.ids] - a.k[a.ids]
        missing = dense(a.k.new_zeros(a.k.shape).index_copy_(0,a.ids,t),y.shape)
        den = norm2(t)
        dd = norm2(diff(t))
        proj = norm2(fh(missing))
        assert dd>1e-12 and den>1e-12 and proj>1e-12
        def replay():
            state = {}
            result = base._unroll(y,m,c,rate,b["venc"],prior_callback(state))[-1]
            return state["z"],result
        if j==0:
            replay()
        torch.cuda.synchronize()
        clock = time.monotonic()
        orig,result = replay()
        torch.cuda.synchronize()
        base_sec = time.monotonic()-clock
        torch.testing.assert_close(orig,z,rtol=0,atol=0)
        torch.testing.assert_close(result,cached["out"],rtol=0,atol=0)
        common = dict(**tags,base_seconds=base_sec)
        zero = dict(G=0.,Gdiff=0.,Gadj=0.,Glow=0.,Ghigh=0.,G1=0.,G2=0.,G3=0.)
        rows.append(dict(**common,name="velocity",head_seconds=0.,**zero,**evaluate_image(result,b,f)))
        for name,net in nets.items():
            torch.cuda.synchronize()
            clock = time.monotonic()
            fresh = MeasuredQueries(y,m,f(z),b["venc"],p.meta[i],cfg)
            delta = predict_delta(fresh,net,name,cfg)
            d = dense(delta,y.shape)
            new_z = z + fh(d)
            torch.cuda.synchronize()
            elapsed = time.monotonic()-clock
            assert torch.isfinite(d).all() and not torch.count_nonzero(d*m)
            img = last_cg(base,b,new_z)
            error = t-delta[a.ids]
            ed = diff(error)
            gains = dict(G=gain(norm2(error),den),Gdiff=gain(norm2(ed),dd),
                         Gadj=gain(norm2(fh(missing-d)),proj),
                         Glow=gain(norm2(error[a.low]),norm2(t[a.low])),
                         Ghigh=gain(norm2(error[~a.low]),norm2(t[~a.low])))
            for jdir in range(3):
                gains["G"+str(jdir+1)] = gain(norm2(ed[:,jdir]),norm2(diff(t)[:,jdir]))
            rows.append(dict(**common,name=name,head_seconds=elapsed,**gains,**evaluate_image(img,b,f)))
            if name=="grid":
                for metric in ("G","Gdiff","Gadj"):
                    assert abs(gains[metric]-float(offline[key][metric]))<2e-7
        for r in rows[-5:]:
            if r["name"] in ("grid","velocity"):
                ref = refs[key+(r["name"],)]
                assert r["mask"]==ref["mask"] and abs(float(ref["relerr"])-r["relerr"])<1e-7
        write_csv(OUT/"windows.csv",rows)
        print(i,j,"Gdiff",{r["name"]:round(r["Gdiff"],6) for r in rows[-4:]},
              "elapsed",round(time.monotonic()-start,1),flush=True)
    assert len(rows)==150
    GUARD.json(OUT/"windows.json",dict(seconds=time.monotonic()-start,rows=len(rows),control_replay=True,
               peak_gib=torch.cuda.max_memory_allocated()/2**30,code=sha256(Path(__file__))))


if __name__=="__main__":
    run()
