"""Descriptive dev check. Six-frame inputs tiled over the full timeline, same eight x indices."""
import csv
import os
import time
from pathlib import Path
import h5py
import numpy as np
import torch
from pilot import Pilot, ROOT, GUARD, read, digest, sampler, last_cg, make_sense_ops, write_csv, sha256
from cache import ChunkFrames
from schedule import blocks
from endpoints import correction
from experiments.geometry.evaluate import heads
from model import compute_velocity_metrics, extract_velocity


def read_extra(p,i,lookup):
    rec=p.records[i]
    assert rec["role"]=="dev"
    w=p.window(i)
    idx=rec["windows"][0]
    xs=np.array(idx["xs"])
    _,nt,nc,nz,ny,nx=p.design["shapes"][rec["id"]]
    prefix="/"+rec["id"]+"/"
    extra=np.setdiff1d(np.arange(nt),idx["ts"])
    v=w["full"]
    full=v.new_empty((1,4,nc,nt,nz,ny,len(xs)))
    full[:,:,:,idx["ts"]]=v
    with h5py.File(lookup[prefix+"kdata_full.mat"],"r",rdcc_nbytes=64*1024**2) as file:
        ds=file["kdata_full"]
        assert list(ds.shape)==p.design["shapes"][rec["id"]]
        # Check one repeated time point before joining the raw and cached portions.
        ts=np.r_[idx["ts"][0],extra]
        frames=ChunkFrames(ds,[(xs,ts,None,None)],512*1024**2)
        slab=torch.from_numpy(frames.read(0,ts,xs)).permute(0,2,1,4,5,3)
        torch.testing.assert_close(slab[:,:,0],v[0,:,:,0],atol=0,rtol=0)
        full[:,:,:,extra]=slab[:,:,1:].unsqueeze(0)
    with np.load(lookup[prefix+"corrmap.npz"],allow_pickle=False) as data:
        shape=tuple(data["shape"])
        assert shape in ((3,1,nz,ny,nx),(3,nt,nz,ny,nx)),shape
        phase=np.zeros(shape,dtype=np.float32)
        phase[tuple(data["coords"].T)]=data["data"].real
        corr=torch.from_numpy(np.take(phase,xs,axis=-1)).unsqueeze(0)
    assert torch.isfinite(full).all() and torch.isfinite(corr).all()
    return full,corr


def pattern(p,i,j,nt,nz,ny):
    item=p.window(i)["masks"][j]
    r=int(item["R"])
    sm=sampler(p.cfg,r) if j<3 else p.uih[r]
    m,info=sm.get(p.records[i]["id"],0,nt,nz,ny)
    assert info["method"]==item["method"]
    mask=torch.tensor(np.broadcast_to(m,(nt,nz,ny)).copy(),dtype=torch.float32)
    assert torch.equal(mask[p.meta[i]["ts"]],item["mask"])
    return mask


def measure(img,target,roi,venc,corr):
    def correct(x):
        x=x.clone()
        x[:,1:]*=torch.exp(-1j*corr)
        vel=extract_velocity(x,venc)
        speed=vel.norm(dim=1)[0][:,roi[0].bool()]
        curve=torch.quantile(speed,.95,dim=1)
        return vel,curve
    tv,a=correct(target)
    pv,b=correct(img)
    rel,ang=compute_velocity_metrics(pv,tv,roi)
    return dict(relerr=float(rel),ang_deg=float(ang),peak_ref=float(a.max()),peak_pred=float(b.max()),
                peak_abs=float(abs(b.max()-a.max())),peak_ref_frame=int(a.argmax()),
                peak_pred_frame=int(b.argmax()),peak_frame_abs=int(abs(b.argmax()-a.argmax())),
                waveform_nrmse=float((a-b).norm()/a.norm().clamp_min(1e-8))),a.tolist(),b.tolist()


@torch.no_grad()
def run():
    win=read(ROOT/"gate.json")["winner"]
    if win is None:
        return
    start=time.monotonic()
    p=Pilot(torch.device("cuda:0"))
    with open(os.environ["FLOW_MAPPING"],encoding="utf-8-sig") as f:
        lookup={r["target_file"]:r["source_file"] for r in csv.DictReader(f)}
    base=p.net("velocity")
    nets=heads(p)
    rows=[]
    traces=[]
    for i,jj in p.examples("dev"):
        if jj!=0:
            continue
        print("Read missing times",i,flush=True)
        full,corr=read_extra(p,i,lookup)
        nt,nz,ny=full.shape[3:6]
        w=p.window(i)
        coils,venc,roi=(w[k].to(p.device) for k in ("coils","venc","roi"))
        f,fh=make_sense_ops(coils,decouple_readout=True)
        full=full.to(p.device)
        corr=corr.to(p.device)
        target=fh(full)
        for j in range(6):
            item=w["masks"][j]
            mask=pattern(p,i,j,nt,nz,ny)
            pred={k:torch.empty_like(target) for k in ("velocity",win)}
            done=[]
            for ids,keep in blocks(nt,6,"tile",cyclic=False):
                m=mask[ids].to(p.device)[None,None,None,:,:,:,None]
                rate=m.new_tensor([item["R"]])
                raw=full[:,:,:,ids]*m
                n=m.sum()*raw.size(1)*raw.size(2)*raw.size(-1)
                scale=(raw.abs().square().sum()/n).sqrt().clamp_min(1e-8)
                y=raw/scale
                state={}
                def capture(k,den,x,r):
                    z=den(x,usrate=r)
                    if k==7:
                        state["z"]=z
                    return z
                out=base._unroll(y,m,coils,rate,venc,capture)[-1]
                znew=correction(nets,win,p.meta[i],state["z"],y,m,venc,f,fh)
                with_head=last_cg(base,dict(inputs=(y,m,coils,rate),venc=venc),znew)
                pred["velocity"][:,:,ids[keep]]=out[:,:,keep]*scale
                pred[win][:,:,ids[keep]]=with_head[:,:,keep]*scale
                done.extend(ids[keep].tolist())
            assert done==list(range(nt))
            for label,img in pred.items():
                scores,a,b=measure(img,target,roi.float(),venc,corr)
                assert np.isfinite(list(scores.values())).all()
                tags=dict(window=i,T=nt,method=item["method"],R=int(item["R"]),name=label)
                rows.append(dict(**tags,mask=digest(mask),**scores))
                traces.extend(dict(**tags,t=t,ref=r,pred=s) for t,(r,s) in enumerate(zip(a,b)))
            write_csv(ROOT/"waveform.csv",rows)
            write_csv(ROOT/"traces.csv",traces)
            print(i,j,"peak AE",*[round(x["peak_abs"],5) for x in rows[-2:]],
                  "elapsed",round(time.monotonic()-start,1),flush=True)
    GUARD.json(ROOT/"waveform.json",dict(head=win,rows=len(rows),code=sha256(Path(__file__)),
               seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
               description="Open tiles of 6, same 8 readout slices, ROI P95 speed with correction map"))


if __name__=="__main__":
    run()
