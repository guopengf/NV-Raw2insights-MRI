"""Create a sealed small-sample design, without opening any test scans."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics

from windows import sha256, GUARD
from workflow import ROOT
from setup_run import CONFIG


def fit_stats(records, shapes, mode):
    pairs = []
    for rec in records:
        if rec["role"] != "train":
            continue
        nt = shapes[rec["id"]][1]
        ids = rec["windows"][0]["ts"]
        for i, a in enumerate(ids):
            for j, b in enumerate(ids):
                if 0 < abs(j - i) <= 2:
                    h = (j - i) / 20 if mode == "index_T_std" else 20 * (b - a) / nt
                    pairs.append((h, math.log(nt / 20)))
    return dict(mean=list(map(statistics.fmean, zip(*pairs))),
                std=list(map(statistics.pstdev, zip(*pairs))), edges=len(pairs))


def prepare(source, out, manifest, teacher):
    source, out = source.resolve(), GUARD.directory(out)
    GUARD.output_root = out
    old = json.loads((source / "run.json").read_text())
    if not old["config"]["training"].get("freeze_backbone") or old["config"]["profile"] != "quick":
        raise ValueError("Expected a frozen quick experiment")
    assert sha256(teacher) == old["teacher_sha256"]
    assert sha256(manifest) == old["manifest"]
    assert sha256(source / "paired/windows.json") == old["windows"]
    records = json.loads((source / "paired/windows.json").read_text())
    assert {r["id"]:r["role"] for r in records} == old["roles"]
    assert sum(r["role"]=="train" for r in records)==18 and sum(r["role"]=="dev" for r in records)==5
    with manifest.open(encoding="utf-8-sig") as f:
        shapes={r["target_file"].split("/")[-2]:json.loads(r["shape"]) for r in csv.DictReader(f)
                if r["target_file"].endswith("/kdata_full.mat") and r["dataset_group"]=="train"}
    assert len(shapes)==694
    design = json.loads((CONFIG / "experiments.json").read_text())
    assert design == old["config"]["temporal"]
    for mode in ["index_T_std", "inr_T_std"]:
        design["variants"][mode]=dict(base="B8F",cut=True,D=mode,
                                      coord_stats=fit_stats(records,shapes,mode))
    sizes={r["id"]:shapes[r["id"]] for r in records}
    train_t=sorted(set(sizes[r["id"]][1] for r in records if r["role"]=="train"))
    refs={}
    for g in ("velocity","index","index_T","inr"):
        check=json.loads((source/g/"freeze_check.json").read_text())
        assert check["unchanged"] and check["step"]==180 and check["epoch"]==10
        assert check["weights"]==sha256(source/g/"last.pt") and check["teacher"]==old["teacher_sha256"]
        refs[g]=check["weights"]
    protocol = dict(source=str(source),shapes=sizes,train_T=train_t,seed=2026,epochs=10,
                    teacher=old["teacher_sha256"], references=refs, windows=old["windows"],
                    base="velocity", rates=[30,40,50], dev_methods=["gaussian","uih"],
                    heads=["same","grid","coord"], wrong="shuffle coord at inference",radius=2,
                    low_radius=0.35,points_per_step=4096,lr=0.0005,eta_min=1e-6,
                    decision=dict(primary="Gaussian, equal weight R then scans",min_G=0.0001,
                                  positive_scans=3,require_positive_adjoint=True,
                                  simple_tie=0.0001,selection="development only, fixed endpoint"))
    for filename, obj in [("design.json",protocol),("d_config.json",design)]:
        dest=out/filename
        if dest.exists():
            assert json.loads(dest.read_text())==obj
        else:
            GUARD.json(dest,obj)
    # Only link immutable cached tensors. Metadata and all locks are private to this run.
    pair=GUARD.directory(out/"paired")
    GUARD.directory(pair/"windows")
    for f in [source/"paired"/"windows.json",source/"paired"/"cache_spec.json",*(source/"paired"/"windows").glob("*")]:
        dst=GUARD.check(pair/f.relative_to(source/"paired"))
        if dst.exists():
            assert sha256(f)==sha256(dst)
        elif f.suffix==".pt":
            os.link(f,dst)
        else:
            shutil.copyfile(f,dst)
    print("Train T",train_t, "nonzero lags", len(train_t)*4)
    print("Standardization", {g:v["coord_stats"] for g,v in design["variants"].items() if "coord_stats" in v})


if __name__=="__main__":
    os.umask(0o077)
    prepare(*(Path(os.environ[k]) for k in ("FROOT","GROOT","FLOW_MANIFEST","FLOW_TEACHER")))
