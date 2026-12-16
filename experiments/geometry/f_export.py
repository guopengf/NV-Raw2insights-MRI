"""Export the paired quick weights and replay measured windows through the standalone model."""
import csv
import torch

from pilot import Pilot, GUARD, read, atomic_save, sha256, metrics
from f_quick import OUT, load_heads, verify_backbone
from f_model import FrozenFlow


@torch.no_grad()
def export():
    p = Pilot(torch.device("cuda:0"))
    base = verify_backbone(p)
    cfg, nets = load_heads(p)
    cfg["models"].pop("grid")
    spec = torch.load(p.old/"velocity/last.pt",map_location="cpu",weights_only=True)["model_config"]
    with (OUT/"windows.csv").open(encoding="utf-8-sig") as file:
        ref = {(int(r["window"]),r["method"],int(r["R"]),r["name"]):r for r in csv.DictReader(file)}
    folder = GUARD.directory(OUT/"bundles")
    checks = {}
    for name in cfg["models"]:
        net = FrozenFlow(base,nets[name],name,cfg)
        path = folder/(name+".pt")
        atomic_save(net.export(spec,read(OUT/"trained.json")["steps"]),path)
        loaded = FrozenFlow.load(path,p.device)
        errors = []
        for i,j in p.examples("dev"):
            if j not in (2,5):
                continue
            b,meta = p.batch(i,j),p.meta[i]
            pred = loaded(*b["inputs"],b["venc"],nt=meta["nt"],fov=meta["fov"])
            saved = ref[i,b["method"],int(b["R"]),name]
            scores = metrics(pred,b)
            errors.append(max(abs(v-float(saved[k])) for k,v in scores.items()))
        if len(errors)!=10 or max(errors)>1e-5:
            raise ValueError("Standalone inference failed to match the paired evaluation")
        checks[name] = dict(sha256=sha256(path),replayed=len(errors),max_error=max(errors))
        print(name,checks[name],flush=True)
    GUARD.json(OUT/"export.json",checks)


if __name__=="__main__":
    export()
