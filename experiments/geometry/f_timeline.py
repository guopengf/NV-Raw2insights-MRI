"""Evaluate all three heads on identical open time tiles and replay both v1 controls."""
import csv
import os
from pathlib import Path
import time

import numpy as np
import torch
from f_quick import OUT, load_heads, verify_backbone, table
from pilot import Pilot, GUARD, make_sense_ops, write_csv, digest, last_cg, sha256
from f_heads import MeasuredQueries, predict_delta, dense, prior_callback
from waveform import read_extra, pattern, measure
from schedule import blocks


def compare_control(tags, scores, controls):
    key = tuple(tags[k] for k in ("window","method","R","name"))
    if key[-1] not in ("velocity","grid"):
        return
    ref = controls[key]
    assert tags["mask"] == ref["mask"]
    for k in ("relerr","ang_deg","peak_abs","peak_frame_abs","waveform_nrmse"):
        if not np.isclose(scores[k], float(ref[k]), atol=1.e-5, rtol=1.e-6):
            raise ValueError((key, k, scores[k], ref[k]))


@torch.no_grad()
def run():
    start = time.monotonic()
    p = Pilot(torch.device("cuda:0"))
    with open(os.environ["FLOW_MAPPING"], encoding="utf-8-sig") as f:
        lookup = {r["target_file"]:r["source_file"] for r in csv.DictReader(f)}
    base = verify_backbone(p)
    cfg, nets = load_heads(p)
    controls = {(int(r["window"]),r["method"],int(r["R"]),r["name"]):r for r in table("waveform.csv")}
    rows, traces = [], []
    names = ["velocity","grid","F1","F2","F3"]
    for i,jj in p.examples("dev"):
        if jj != 0:
            continue
        print("Reading matching slab", i, flush=True)
        full, corr = read_extra(p,i,lookup)
        nt,nz,ny = full.shape[3:6]
        w = p.window(i)
        c,venc,roi = (w[k].to(p.device) for k in ("coils","venc","roi"))
        f,fh = make_sense_ops(c,decouple_readout=True)
        full,corr = full.to(p.device),corr.to(p.device)
        target = fh(full)
        for j in range(6):
            item = w["masks"][j]
            mask = pattern(p,i,j,nt,nz,ny)
            pred = {k:torch.empty_like(target) for k in names}
            emitted = []
            for ids,keep in blocks(nt,6,"tile",cyclic=False):
                m = mask[ids].to(p.device)[None,None,None,:,:,:,None]
                rate = m.new_tensor([item["R"]])
                raw = full[:,:,:,ids]*m
                count = m.sum()*raw.size(1)*raw.size(2)*raw.size(-1)
                scale = (raw.abs().square().sum()/count).sqrt().clamp_min(1e-8)
                y = raw/scale
                state = {}
                out = base._unroll(y,m,c,rate,venc,prior_callback(state))[-1]
                pred["velocity"][:,:,ids[keep]] = out[:,:,keep]*scale
                b = dict(inputs=(y,m,c,rate),venc=venc)
                z = state["z"]
                a = MeasuredQueries(y,m,f(z),venc,p.meta[i],cfg)
                for name,net in nets.items():
                    d = predict_delta(a,net,name,cfg)
                    znew = z + fh(dense(d,y.shape))
                    adjusted = last_cg(base,b,znew)
                    pred[name][:,:,ids[keep]] = adjusted[:,:,keep]*scale
                emitted.extend(ids[keep].tolist())
            assert emitted==list(range(nt))
            mid = digest(mask)
            for name,img in pred.items():
                scores,ref,val = measure(img,target,roi.float(),venc,corr)
                assert np.isfinite(list(scores.values())).all()
                tags = dict(window=i,T=nt,method=item["method"],R=int(item["R"]),name=name,mask=mid)
                compare_control(tags,scores,controls)
                rows.append(dict(**tags,**scores))
                traces.extend(dict(**tags,t=t,ref=r,pred=s) for t,(r,s) in enumerate(zip(ref,val)))
            write_csv(OUT/"waveform.csv",rows)
            write_csv(OUT/"traces.csv",traces)
            print(i,j,"RelErr", {r["name"]:round(r["relerr"],6) for r in rows[-len(names):]},
                  "elapsed",round(time.monotonic()-start,1),flush=True)
    assert len(rows)==150
    GUARD.json(OUT/"waveform.json",dict(rows=len(rows),code=sha256(Path(__file__)),
               seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
               verified_controls=len(controls),frames=6,readouts=8))


if __name__=="__main__":
    run()
