import os
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from experiments.paper.common.manifest import read_manifest
from cohort import subject_id
from windows import read_params,shape_for


def spacing(case):
    raw = read_params(case["files"]["params.csv"])
    return tuple(round(float(x),2) for x in raw["resolution"].split(";"))


def candidates():
    records = json.loads((Path(os.environ["GROOT"])/"paired/windows.json").read_text())
    scans,_ = read_manifest(Path(os.environ["FLOW_MANIFEST"]), Path(os.environ["FLOW_MAPPING"]))
    train = [s for s in scans if s["dataset_group"]=="train"]
    assert len(train)==694
    with ThreadPoolExecutor(4) as worker:
        grids = dict(zip((s["case_id"] for s in train),worker.map(spacing,train)))
    used = {subject_id(r["id"]) for r in records}
    used.update(subject_id(c["case_id"]) for c in scans if c["dataset_group"]!="train")
    ids = {r["id"] for r in records if r["role"]=="train"}
    seen = {grids[k][1:] for k in ids}
    nt = {shape_for(s)[1] for s in train if s["case_id"] in ids}
    extra = []
    for s in train:
        k = s["case_id"]
        if subject_id(k) in used or not k.endswith("_Aorta"):
            continue
        sp = grids[k][1:]
        # >0.1 mm in at least one phase-encoding axis vs every training geometry.
        margin = min(max(abs(v-w) for v,w in zip(sp,g)) for g in seen)
        if margin > .10001 and shape_for(s)[1] not in nt:
            extra.append(s)
    return extra,grids,seen,nt


import argparse
from statistics import mean
import csv

import h5py
import numpy as np
import torch

from cache import ChunkFrames
from windows import as_complex,plan_windows,sampler,GUARD,sha256
from pilot import Pilot,make_sense_ops,write_csv,read,last_cg,digest
from f_quick import OUT,load_heads,verify_backbone
from f_full import scan_meta
from f_heads import MeasuredQueries,prior_callback,predict_delta,dense
from schedule import blocks
from waveform import measure


def read_slab(case,cfg,device):
    if case["dataset_group"]!="train":
        raise ValueError("Only the remaining original Train scans may be used")
    paths = case["files"]
    shape = shape_for(case)
    nt,nz,ny = shape[1],shape[3],shape[4]
    meta = scan_meta(case)
    with h5py.File(paths["segmask.mat"],"r") as hf:
        roi = hf["segmask"][...]>0.5
    plans = plan_windows(case["case_id"],shape,roi,cfg,"dev")
    xs = plans[0][0]
    mask = torch.from_numpy(np.take(roi,xs,axis=-1))[None]
    if not mask.any():
        raise ValueError("Empty ROI")
    with h5py.File(paths["coilmap.mat"],"r") as hf:
        coils = torch.from_numpy(np.take(as_complex(hf["coilmap"][...]),xs,axis=-1))
    coils = coils/coils.norm(dim=0,keepdim=True).clamp_min(1e-8)
    with h5py.File(paths["kdata_full.mat"],"r",rdcc_nbytes=128*1024**2) as hf:
        data = hf["kdata_full"]
        assert list(data.shape)==shape
        ts = np.arange(nt)
        raw = ChunkFrames(data,[(xs,ts,None,None)],512*1024**2).read(0,ts,xs)
        full = torch.from_numpy(raw).permute(0,2,1,4,5,3).contiguous()[None]
    with np.load(paths["corrmap.npz"],allow_pickle=False) as arr:
        phase = np.zeros(tuple(arr["shape"]),dtype=np.float32)
        assert phase.shape==(3,1,nz,ny,shape[-1])
        phase[tuple(arr["coords"].T)] = arr["data"].real
        corr = torch.from_numpy(np.take(phase,xs,axis=-1))[None]
    venc = torch.tensor([float(t) for t in read_params(paths["params.csv"])["VENC"].split(";")])[None]
    tensors = [full,coils[None],venc,mask.float(),corr]
    assert all(torch.isfinite(x).all() for x in tensors)
    return meta, [t.to(device) for t in tensors]


@torch.no_grad()
def evaluate(rank,world):
    assert read(OUT/"decision.json")["selected"] in ("velocity","F1","F2","F3")
    p = Pilot(torch.device("cuda:0"))
    base = verify_backbone(p)
    cfg,nets = load_heads(p)
    scans,spacing_by_id,_,_ = candidates()
    assert len(scans)==len(set(subject_id(c["case_id"]) for c in scans))==9
    rows = []
    for n,case in enumerate(scans):
        if n%world!=rank:
            continue
        print("Read extra scan",n+1,flush=True)
        meta,(full,c,v,roi,corr) = read_slab(case,p.cfg,p.device)
        nt,nz,ny = full.shape[3:6]
        f,fh = make_sense_ops(c,decouple_readout=True)
        target = fh(full)
        sy,sz = spacing_by_id[case["case_id"]][1:]
        for method in ("gaussian","uih"):
            sm = sampler(p.cfg,50) if method=="gaussian" else p.uih[50]
            raw,info = sm.get(case["case_id"],0,nt,nz,ny)
            assert info["method"]==method
            mask = torch.from_numpy(np.broadcast_to(raw,(nt,nz,ny)).copy()).float()
            pred = {name:torch.empty_like(target) for name in ("velocity","grid","F1","F2","F3")}
            visited = []
            for ids,keep in blocks(nt,6,"tile",cyclic=False):
                m = mask[ids].to(p.device)[None,None,None,:,:,:,None]
                r = m.new_tensor([50.])
                acquired = full[:,:,:,ids]*m
                nn = m.sum()*acquired.size(1)*acquired.size(2)*acquired.size(-1)
                scale = (acquired.abs().square().sum()/nn).sqrt().clamp_min(1e-8)
                y = acquired/scale
                state = {}
                plain = base._unroll(y,m,c,r,v,prior_callback(state))[-1]
                pred["velocity"][:,:,ids[keep]] = plain[:,:,keep]*scale
                z = state["z"]
                q = MeasuredQueries(y,m,f(z),v,meta,cfg)
                for name,net in nets.items():
                    update = predict_delta(q,net,name,cfg)
                    zp = z+fh(dense(update,y.shape))
                    image = last_cg(base,dict(inputs=(y,m,c,r),venc=v),zp)
                    pred[name][:,:,ids[keep]] = image[:,:,keep]*scale
                visited.extend(ids[keep].tolist())
            assert visited==list(range(nt))
            for name,image in pred.items():
                scores,_,_ = measure(image,target,roi,v,corr)
                assert np.isfinite(list(scores.values())).all()
                rows.append(dict(scan=n+1,T=nt,Z=nz,Y=ny,sy=sy,sz=sz,method=method,R=50,
                                 name=name,mask=digest(mask),**scores))
            write_csv(OUT/f"spacing_{rank}.csv",rows)
            print(n+1,method,[round(x["relerr"],7) for x in rows[-5:]],flush=True)


def summarize(world):
    records = []
    for i in range(world):
        with (OUT/f"spacing_{i}.csv").open(encoding="utf-8-sig") as f:
            records.extend(csv.DictReader(f))
    assert len(records)==90
    result = []
    for m in ("gaussian","uih"):
        subset = [x for x in records if x["method"]==m]
        ref = {x["scan"]:x for x in subset if x["name"]=="velocity"}
        for name in ("velocity","grid","F1","F2","F3"):
            vals = [x for x in subset if x["name"]==name]
            assert len(vals)==len(set(x["scan"] for x in vals))==len(ref)==9
            assert all(x["mask"]==ref[x["scan"]]["mask"] for x in vals)
            row = dict(method=m,name=name,R=50,scans=9)
            for f in ("relerr","ang_deg","peak_abs","waveform_nrmse"):
                vals_diff = [float(x[f])-float(ref[x["scan"]][f]) for x in vals]
                row[f] = mean(float(x[f]) for x in vals)
                row["delta_"+f] = mean(vals_diff)
                row["lower_"+f] = sum(v<0 for v in vals_diff)
            result.append(row)
    write_csv(OUT/"spacing_means.csv",result)
    GUARD.json(OUT/"spacing.json",dict(scans=9,R=50,decision=sha256(OUT/"decision.json"),
               code=sha256(Path(__file__)),selection="Unseen T AND in-plane spacing, aorta, original Train only"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank",type=int,default=0)
    parser.add_argument("--world",type=int,default=1)
    parser.add_argument("--summarize",action="store_true")
    args = parser.parse_args()
    if not 0<=args.rank<args.world<=9:
        parser.error("Invalid shard")
    if args.summarize:
        summarize(args.world)
    else:
        evaluate(args.rank,args.world)
        if args.world==1:
            summarize(1)
