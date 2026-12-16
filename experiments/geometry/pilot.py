"""Private quick-cohort I/O. Input images are read only. No test access."""
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from windows import GUARD, atomic_save, make_batch, read_params, read_window, sampler, sha256
from transfer import construct
from velocity_cg import relative_venc
from model import make_sense_ops, metrics

os.umask(0o077)
ROOT = Path(os.environ["GROOT"]).resolve()
GUARD.output_root = ROOT


def read(p):
    return json.loads(p.read_text())


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def write_csv(path, rows):
    tmp = GUARD.check(path.with_suffix(".pending"))
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


class Pilot:
    def __init__(self, device):
        self.device = device
        self.design = plan = read(ROOT/"design.json")
        self.old = Path(plan["source"])
        prev = read(self.old/"run.json")
        self.cfg = prev["config"]
        self.records = read(ROOT/"paired/windows.json")
        assert sha256(ROOT/"paired/windows.json")==plan["windows"]==prev["windows"]
        assert self.cfg["training"]["freeze_backbone"] and self.cfg["seed"]==plan["seed"]
        assert sha256(Path(os.environ["FLOW_MAPPING"]))==prev["mapping"]
        with open(os.environ["FLOW_MAPPING"],encoding="utf-8-sig") as f:
            lookup={r["target_file"]:r["source_file"] for r in csv.DictReader(f)}
        self.meta = []
        for record in self.records:
            key=record["id"]
            assert record["role"] in ("train","dev") and prev["roles"][key]==record["role"]
            shape = plan["shapes"][key]
            meta=read_params(lookup["/"+key+"/params.csv"])
            fov=list(map(float,meta['FOV'].split(";")))
            res=list(map(float,meta['resolution'].split(";")))
            assert list(map(int,meta["matrix_size"].split(";")))==shape
            assert all(x>0 and math.isclose(x, r*n, rel_tol=.02, abs_tol=1.)
                       for x,r,n in zip(fov,res,reversed(shape[-3:])))
            ts=record["windows"][0]["ts"]
            assert all(b==a+1 for a,b in zip(ts,ts[1:]))
            self.meta.append(dict(nt=shape[1],fov=fov,ts=ts))
        self.uih={r:sampler({**self.cfg,"data":{**self.cfg["data"],"dev_method":"uih"}},r)
                  for r in plan["rates"]}

    @lru_cache(maxsize=24)
    def window(self,i):
        record=self.records[i]
        win,=record["windows"]
        path=ROOT/"paired/windows"/win["file"]
        assert sha256(path)==win["sha256"]
        data=read_window(path,torch.device("cpu"))
        for pattern,stored in zip(data["masks"],win["masks"]):
            assert digest(pattern["mask"])==stored["sha256"]
        if record["role"]=="dev":
            nt=self.meta[i]["nt"]
            nz,ny=data["full"].shape[-3:-1]
            assert [m["R"] for m in data["masks"]]==self.design["rates"]
            for r,sm in self.uih.items():
                m,info=sm.get(record["id"],0,nt,nz,ny)
                m=np.broadcast_to(m,(nt,nz,ny))[self.meta[i]["ts"]].copy()
                assert np.all(m==m[:1]) and info["method"]=="uih"
                data["masks"].append(dict(mask=torch.tensor(m,dtype=torch.uint8),R=float(r),
                                          method="uih",seed=int(info["seed"])))
        return data

    def examples(self, role):
        for i,rec in enumerate(self.records):
            if rec["role"]==role:
                for j in range(10 if role=="train" else 6):
                    yield i,j

    def batch(self,i,j):
        win=self.window(i)
        gpu={k:(v.to(self.device) if torch.is_tensor(v) else v) for k,v in win.items()}
        return make_batch(gpu,j,True)

    def net(self,name):
        if name=="teacher":
            path=Path(os.environ["FLOW_TEACHER"])
            assert sha256(path)==self.design["teacher"]
            cfg={**self.cfg,"training":{**self.cfg["training"],"freeze_backbone":False}}
            net=construct(cfg,"continue",self.device,teacher=path)[0]
        else:
            root=self.old if name in self.design["references"] else ROOT
            path=root/name/"last.pt"
            if root==self.old:
                assert sha256(path)==self.design["references"][name]
            cfg=read(root/"run.json")["config"]
            state=torch.load(path,map_location="cpu",weights_only=True)
            assert state["experiment"]==name and state["step"]==180 and state["epoch"]==10
            net,opts,n=construct(cfg,name,self.device,False)
            assert state["model_config"]==opts
            net.load_state_dict(state["model"],strict=True)
        return net.eval().requires_grad_(False)

    def prior_path(self,i,j):
        return ROOT/"priors"/f"{i:02d}_{j:02d}.pt"

    def prior(self,i,j,batch):
        p=self.prior_path(i,j)
        meta=read(p.with_suffix(".json"))
        assert meta["base"]==self.design["references"]["velocity"]
        assert meta["mask"]==digest(batch["mask"]) and meta["sha256"]==sha256(p)
        return torch.load(p,map_location=self.device,weights_only=True)


def last_cg(net,batch,z):
    y,mask,coils,rate=batch["inputs"]
    _,adj=make_sense_ops(coils,decouple_readout=True)
    ahy=adj(mask*y)
    # Original stage recomputes lambda, phase, measurement residual, attention and solver.
    return net.stage(7,ahy,ahy,mask,coils,rate,relative_venc(batch["venc"],y),
                     prior=lambda *args:z)


@torch.no_grad()
def materialize():
    t0=time.monotonic()
    pilot=Pilot(torch.device("cuda:0"))
    net=pilot.net("velocity")
    teacher=pilot.net("teacher")
    for k,v in net.base.state_dict().items():
        assert torch.equal(v,teacher.base.state_dict()[k])
    GUARD.directory(ROOT/"priors")
    runs=list(pilot.examples("dev"))+list(pilot.examples("train"))
    for n,(i,j) in enumerate(runs):
        dst=pilot.prior_path(i,j)
        b=pilot.batch(i,j)
        if dst.with_suffix(".json").exists():
            pilot.prior(i,j,b)
            continue
        state={}
        def capture(k,den,x,r):
            z=den(x,usrate=r)
            if k==7:
                state["z"]=z
            return z
        y,mask,s,rate=b["inputs"]
        out=net._unroll(y,mask,s,rate,b["venc"],capture)[-1]
        assert torch.isfinite(out).all() and torch.isfinite(state["z"]).all()
        if pilot.records[i]["role"]=="dev":
            state["out"]=out
            test=last_cg(net,b,state["z"])
            torch.testing.assert_close(out,test,atol=0,rtol=0)
            if j in [0,3]:
                torch.testing.assert_close(out,net(y,mask,s,rate,b["venc"])[-1],atol=0,rtol=0)
        atomic_save({k:v.cpu().contiguous() for k,v in state.items()},dst)
        GUARD.json(dst.with_suffix(".json"),dict(mask=digest(mask),base=pilot.design["references"]["velocity"],
                   method=b["method"],R=b["R"],sha256=sha256(dst),scale=b["scale"].item()))
        if n%10==0 or n+1==len(runs):
            print("Cached",n+1,"of",len(runs),round(time.monotonic()-t0,1),"s",flush=True)
    GUARD.json(ROOT/"priors/complete.json",dict(count=len(runs),seconds=time.monotonic()-t0))


if __name__=="__main__":
    materialize()
