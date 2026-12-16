"""Replay the frozen quick comparison against the original FlowMoDL on Train scans."""
import csv
import argparse
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from pilot import Pilot, ROOT, GUARD, read, sha256, digest, sampler, write_csv, last_cg, make_sense_ops
from f_stress import candidates, read_slab
from f_quick import OUT
from f_heads import MeasuredQueries, predict_delta, dense, prior_callback
from f_model import FrozenFlow
from waveform import read_extra, pattern, measure
from schedule import blocks
from model import FlowMoDL
from utils.metrics import compute_nrmse, compute_ssim

from f_compare_report import summarize

if not __debug__:
    raise RuntimeError("Run without -O so the pairing and weight checks are active")
DEST = Path(os.environ["PAIR_DIR"]).absolute()
if DEST.resolve() != DEST or DEST.parent != OUT.parent or DEST in (OUT, ROOT):
    raise ValueError("PAIR_DIR must be a distinct non-symlink sibling of GROOT and F_OUT")
GUARD.output_root = DEST
NAMES=["FlowMoDL","B8F","F3"]
RATES=(30,40,50)
MASKS=("gaussian","uih")
SHARDS=(("D01","D04","D05","S01","S04","S07","S09"),
        ("S02","D02","D03","S03","S05","S06","S08"))
def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def setup():
    p=Pilot(torch.device("cuda:0"))
    wrapper=p.net("teacher")
    original=wrapper.base
    assert type(original) is FlowMoDL and len(original.cascades)==8 and original.decouple_readout
    assert all(k.dc_iters==30 for k in original.cascades)
    assert sum(x.numel() for x in original.parameters())==1289232
    assert wrapper.logit is None and wrapper.rotations is None
    # read_extra and read_slab already return hybrid-space measurements after readout IFFT.
    original.decouple_readout=False
    path=OUT/"bundles/F3.pt"
    assert sha256(path)==read(OUT/"export.json")["F3"]["sha256"]
    augmented=FrozenFlow.load(path,p.device)
    assert augmented.name=="F3"
    assert sum(x.numel() for x in augmented.parameters())==1293712
    assert len(original.state_dict())==136
    assert all(torch.equal(x,augmented.base.base.state_dict()[k]) for k,x in original.state_dict().items())
    assert not any(x.requires_grad for n in (original,augmented) for x in n.parameters())
    dev=[i for i,r in enumerate(p.records) if r["role"]=="dev"]
    stress,_,_,_=candidates()
    assert len(dev)==5 and len(stress)==9
    with open(os.environ["FLOW_MAPPING"],encoding="utf-8-sig") as f:
        files={v["target_file"]:v["source_file"] for v in csv.DictReader(f)}
    previous={}
    # The spacing check can have been run in one process or distributed shards.
    spacing = [r for path in sorted(OUT.glob("spacing_[0-9].csv")) for r in rows(path)]
    for batch,src in [("D",rows(OUT/"waveform.csv")),("S",spacing)]:
        for r in src:
            if r["name"] not in ("F3","velocity"):
                continue
            case="D%02d"%(dev.index(int(r["window"]))+1) if batch=="D" else "S%02d"%int(r["scan"])
            key = (case, r["method"], int(r["R"]), "B8F" if r["name"] == "velocity" else "F3")
            if key in previous and r != previous[key]:
                raise ValueError(f"Inconsistent reference files for {key}")
            previous[key] = r
    assert len(previous)==96
    return p,wrapper,augmented,dev,stress,files,previous


def load(p,dev,stress,files,case):
    pos=int(case[1:])-1
    if case.startswith("D"):
        i=dev[pos]
        ac=p.records[i]["id"]
        full,corr=read_extra(p,i,files)
        w=p.window(i)
        c,v,roi=(w[k] for k in ("coils","venc","roi"))
        meta=p.meta[i]
    else:
        subj=stress[pos]
        ac=subj["case_id"]
        meta,(full,c,v,roi,corr)=read_slab(subj,p.cfg,torch.device("cpu"))
    return ac,meta,(full,c,v,roi.float(),corr)


def get_mask(p,dev,case,ac,meth,r,nt,z,y):
    if case.startswith("D"):
        return pattern(p,dev[int(case[1:])-1],MASKS.index(meth)*3+RATES.index(r),nt,z,y)
    sm=sampler(p.cfg,r) if meth=="gaussian" else p.uih[r]
    pat,info=sm.get(ac,0,nt,z,y)
    assert info["method"]==meth
    return torch.tensor(np.broadcast_to(pat,(nt,z,y)).copy(),dtype=torch.float32)


@torch.no_grad()
def reconstruct(teacher,combo,full,c,v,mask,meta,rate,check=False):
    nt=full.shape[3]
    f,adj=make_sense_ops(c,decouple_readout=True)
    outs={n:full.new_empty(1,4,nt,*full.shape[-3:]) for n in NAMES}
    emitted=[]
    for n,(ids,keep) in enumerate(blocks(nt,6,"tile",cyclic=False)):
        m=mask[ids].to(c.device)[None,None,None,:,:,:,None]
        r=m.new_tensor([float(rate)])
        raw=full[:,:,:,ids]*m
        count=m.sum()*raw.size(1)*raw.size(2)*raw.size(-1)
        scale=(raw.abs().square().sum()/count).sqrt().clamp_min(1e-8)
        y=raw/scale
        # Author's forward method and original scalar-lambda solve.
        orig=teacher.base(y,m,f,adj,usrate=r,training=False)[-1]
        state={}
        base=combo.base._unroll(y,m,c,r,v,prior_callback(state))[-1]
        z=state["z"]
        a=MeasuredQueries(y,m,f(z),v,meta,combo.design)
        delta=predict_delta(a,combo.head,combo.name,combo.design)
        new_z=z+adj(dense(delta,y.shape))
        new=last_cg(combo.base,dict(inputs=(y,m,c,r),venc=v),new_z)
        if check and n==0:
            torch.testing.assert_close(orig,teacher(y,m,c,r)[-1],atol=0,rtol=0)
            torch.testing.assert_close(new,combo(y,m,c,r,v,nt=nt,fov=meta["fov"]),atol=0,rtol=0)
        for key,x in zip(NAMES,(orig,base,new)):
            outs[key][:,:,ids[keep]]=x[:,:,keep]*scale
        emitted.extend(ids[keep].tolist())
    assert emitted==list(range(nt))
    return outs


@torch.no_grad()
def run(shard):
    start=time.monotonic()
    p,teacher,combo,dev,stress,files,previous=setup()
    signature=dict(original=sha256(Path(os.environ["FLOW_TEACHER"])),code=sha256(Path(__file__)),
                   f3=sha256(OUT/"bundles/F3.pt"),windows=p.design["windows"],
                   geometry=sha256(OUT/"design.json"),mapping=sha256(Path(os.environ["FLOW_MAPPING"])))
    print("Loaded",type(teacher.base).__name__,"and F3, all 136 backbone tensors matched",flush=True)
    jobs = []
    for case in (SHARDS[shard] if shard is not None else sum(SHARDS, ())):
        done = DEST / (case + ".json")
        if not done.exists():
            jobs.append(case)
            continue
        proof = read(done)
        if signature != proof["signature"] or proof["sha"] != sha256(DEST / (case + ".csv")):
            raise RuntimeError(f"{case} changed, use a fresh PAIR_DIR")
    with ThreadPoolExecutor(1) as pool:
        def prepare(case):
            print("Loading",case,"seconds",round(time.monotonic()-start,1),flush=True)
            return pool.submit(load,p,dev,stress,files,case)
        pending=prepare(jobs[0]) if jobs else None
        for idx,case in enumerate(jobs):
            ac,meta,data=pending.result()
            pending=prepare(jobs[idx+1]) if idx+1<len(jobs) else None
            full,c,v,roi,corr=(x.to(p.device) for x in data)
            del data
            nt,nz,ny=full.shape[3:6]
            assert nt==meta["nt"] and full.size(-1)==8 and roi.sum()>0
            _,fh=make_sense_ops(c,decouple_readout=True)
            target=fh(full)
            print("Ready",case,"T",nt,"elapsed",round(time.monotonic()-start,1),flush=True)
            results,curves=[],[]
            for meth in MASKS:
                for rate in (50,30,40):
                    mask=get_mask(p,dev,case,ac,meth,rate,nt,nz,ny)
                    tag=dict(case=case,group="dev5" if case.startswith("D") else "extra9",region=ac.split("_")[-1],
                             nt=nt,method=meth,R=rate,mask=digest(mask))
                    outs=reconstruct(teacher,combo,full,c,v,mask,meta,rate,check=(not results))
                    for name in NAMES:
                        pred=outs[name]
                        scores,gt,trace=measure(pred,target,roi,v,corr)
                        ref=previous.get((case,meth,rate,name))
                        err=None
                        if ref:
                            assert tag["mask"]==ref["mask"],tag
                            err=max(abs(value-float(ref[k])) for k,value in scores.items())
                            assert err<1e-5,(case,rate,meth,name,err)
                        scores.update(nrmse=float(compute_nrmse(pred.abs(),target.abs(),roi)),
                                      ssim=float(compute_ssim(pred.abs(),target.abs(),roi)))
                        assert np.isfinite(list(scores.values())).all()
                        results.append(dict(**tag,name=name,**scores,prior_maxdiff=err))
                        curves.extend(dict(case=case,method=meth,R=rate,name=name,t=t,ref=x,pred=y)
                                      for t,(x,y) in enumerate(zip(gt,trace)))
                    print(case,meth,rate,"RelErr",*[round(x["relerr"],7) for x in results[-3:]],
                          "elapsed",round(time.monotonic()-start,1),flush=True)
                    write_csv(DEST/(case+".csv"),results)
                    del outs
            assert len(results)==18
            write_csv(DEST/(case+"_curves.csv"),curves)
            GUARD.json(DEST/(case+".json"),dict(signature=signature,case=case,nt=nt,
                       matched=sum(v["prior_maxdiff"] is not None for v in results),native_equal=True,
                       f3_replay=True,rows=18,sha=sha256(DEST/(case+".csv")),
                       peak_gib=torch.cuda.max_memory_allocated()/2**30))
            del full,c,roi,v,corr,target
    print("done",shard,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shard", type=int, choices=(0, 1), help="Run only one of two GPU workers")
    mode.add_argument("--summarize", action="store_true", help="Pool finished cases without inference")
    args = parser.parse_args()
    GUARD.directory(DEST)
    if not args.summarize:
        run(args.shard)
    if args.shard is None:
        summarize(DEST, GUARD)
