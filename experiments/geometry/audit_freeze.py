"""Check every saved backbone tensor and every optimizer slot before diagnostics."""
import os
from pathlib import Path
import torch
from pilot import GUARD, ROOT, read, sha256
from transfer import construct


def check():
    design=read(ROOT/"design.json")
    cfg=read(ROOT/"run.json")
    old=read(Path(design["source"])/"run.json")
    teacher=Path(os.environ["FLOW_TEACHER"])
    assert sha256(teacher)==design["teacher"]==cfg["teacher_sha256"]
    for key in ("manifest","mapping","dataset_root","masks","roles","teacher_sha256","windows","times_sha256"):
        assert cfg[key]==old[key],key
    modified=cfg["config"]
    assert modified["training"]["freeze_backbone"]
    names=("index_T_std","inr_T_std")
    restored=read(ROOT/"run.json")["config"]
    for name in names:
        restored["temporal"]["variants"].pop(name)
        assert restored["experiments"].pop(name)==old["config"]["experiments"]["index_T"]
    assert restored==old["config"]
    for name in names:
        torch.manual_seed(modified["seed"])
        net,_,count=construct(modified,name,torch.device("cpu"),teacher=teacher)
        route=ROOT/name
        path=route/"last.pt"
        ck=torch.load(path,map_location="cpu",weights_only=True)
        done=read(route/"done.json")
        assert done["steps"]==ck["step"]==180 and done["epoch"]==ck["epoch"]==10
        assert done["parameters"]==count==9904
        assert ck["experiment"]==name and ck["signature"]=={"run":sha256(ROOT/"run.json")}
        model=ck["model"]
        start=net.state_dict()
        assert set(model)==set(start) and all(torch.isfinite(w).all() for w in model.values())
        fixed={k:w for k,w in start.items() if k.startswith("base.")}
        assert len(fixed)==136 and all(torch.equal(w,model[k]) for k,w in fixed.items())
        for k,w in net.named_buffers():
            assert torch.equal(w,model[k]),k
        new={k:p for k,p in net.named_parameters() if p.requires_grad}
        assert all(not k.startswith("base.") for k in new)
        opt=ck["optimizer"]
        assert len(opt["param_groups"])==1 and opt["param_groups"][0]["initial_lr"]==modified["training"]["new_lr"]
        assert len(opt["state"])==len(new)==16
        assert sum(v["exp_avg"].numel() for v in opt["state"].values())==count
        assert all(int(v["step"])==ck["step"] for v in opt["state"].values())
        changes={k:float((p.detach()-model[k]).norm()) for k,p in new.items()}
        assert all(x>0 for x in changes.values())
        report=dict(variant=name,step=ck["step"],epoch=ck["epoch"],
                    fixed_parameters=sum(w.numel() for w in net.base.parameters()),
                    fixed_tensors=len(fixed),unchanged=True,trained=count,optimizer_tensors=len(new),
                    weights=sha256(path),teacher=design["teacher"],diff_l2=changes)
        GUARD.json(route/"freeze_check.json",report)
        print(name,"verified",len(fixed),"unchanged",count,"updated")


if __name__=="__main__":
    check()
