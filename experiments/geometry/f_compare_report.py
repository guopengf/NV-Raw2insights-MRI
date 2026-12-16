"""Reading only paired device outputs, aggregate masks and rates within each scan first."""
from pathlib import Path
import hashlib
import json
from collections import defaultdict
import math
import csv
import numpy as np
from statistics import mean,median

MODELS=("FlowMoDL","B8F","F3")
METRICS=("relerr","ang_deg","nrmse","ssim","peak_abs","waveform_nrmse","peak_frame_abs")
CASES=[f"D{i:02d}" for i in range(1,6)]+[f"S{i:02d}" for i in range(1,10)]
GRPS={"all14":CASES,"dev5":CASES[:5],"extra9":CASES[5:]}
METHODS=("gaussian","uih")
RATES=(30,40,50)
def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def js(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,data):
    with p.open("w",newline="",encoding="utf-8-sig") as f:
        csvout=csv.DictWriter(f,list(data[0]))
        csvout.writeheader()
        csvout.writerows(data)

def gain(k,a,b):
    return (b-a) if k=="ssim" else (a-b)

def gather(P, guard):
    data,curves=[],[]
    signatures=[]
    for scan in CASES:
        proof=js(P/(scan+".json"))
        signatures.append(proof["signature"])
        assert proof["native_equal"] and proof["f3_replay"] and proof["case"]==scan
        dest=P/(scan+".csv")
        assert sha(dest)==proof["sha"]
        cur=read(dest)
        assert len(cur)==18 and {r["case"] for r in cur}=={scan}
        assert len([r for r in cur if r["prior_maxdiff"]])==proof["matched"]==(12 if scan[0]=="D" else 4)
        refs=defaultdict(list)
        for row in read(P/(scan+"_curves.csv")):
            refs[(row["method"],int(row["R"]),row["name"])].append(row)
            curves.append(row)
        for r in cur:
            r["R"]=int(r["R"])
            r["nt"]=int(r["nt"])
            assert r["nt"]==proof["nt"]
            for metric in (*METRICS,"peak_ref","peak_pred"):
                r[metric]=float(r[metric])
                assert math.isfinite(r[metric])
            trace=refs[(r["method"],r["R"],r["name"])]
            assert [int(v["t"]) for v in trace]==list(range(r["nt"]))
            assert max(float(v["ref"]) for v in trace)==r["peak_ref"]
            assert max(float(v["pred"]) for v in trace)==r["peak_pred"]
            assert abs(abs(r['peak_ref']-r['peak_pred'])-r['peak_abs'])<1e-4
            data.append(r)
        for t in METHODS:
            for u in RATES:
                sub=[r for r in cur if r["R"]==u and r["method"]==t]
                assert {r["name"] for r in sub}==set(MODELS)
                assert len({r['mask'] for r in sub})==len({r['peak_ref'] for r in sub})==1
                assert len({tuple(x["ref"] for x in refs[t,u,name]) for name in MODELS})==1
    assert all(s==signatures[0] for s in signatures)
    assert len(data)==252
    assert max(float(r["prior_maxdiff"] or 0) for r in data)<1e-5
    write(guard.check(P/"matched_inference.csv"),data)
    write(guard.check(P/"peak_traces.csv"),curves)
    return data

def paired(data, P, guard):
    out=[]
    for case in CASES:
        raw=[r for r in data if r["case"]==case]
        for meth in ("all",*METHODS):
            for rate in ("all",*RATES):
                subset=[r for r in raw if (meth=="all" or r['method']==meth) and (rate=="all" or r['R']==rate)]
                meta={k:raw[0][k] for k in ("case","group","region","nt")}
                row=dict(**meta,method=meth,R=rate)
                for n in MODELS:
                    for k in METRICS:
                        row[n+"_"+k]=mean(r[k] for r in subset if r["name"]==n)
                for k in METRICS:
                    a,b,c=[row[n+"_"+k] for n in MODELS]
                    row["gain_"+k]=gain(k,a,c)
                    row["gain_pct_"+k]=100*gain(k,a,c)/a if a else None
                    row["B8F_vs_Flow_"+k]=gain(k,a,b)
                    row["F3_vs_B8F_"+k]=gain(k,b,c)
                out.append(row)
    write(guard.check(P/"paired_by_case.csv"),out)
    return out


def report(t, P, guard):
    rng=np.random.default_rng(20261216)
    out=[]
    for group,scans in GRPS.items():
        # Scan level bootstrap stratified by the two cohorts.
        n=len(scans)
        b=20000
        parts=[np.array([i for i,s in enumerate(scans) if s[0]==k]) for k in ("D","S")]
        inds=np.concatenate([rng.choice(p,(b,len(p))) for p in parts if len(p)],axis=1)
        for meth in ("all",*METHODS):
            for rate in ("all",*RATES):
                sub=[x for x in t if x["method"]==meth and x["R"]==rate and x["case"] in scans]
                assert [r["case"] for r in sub]==scans
                for k in METRICS:
                    arr=np.array([[r[m+"_"+k] for m in MODELS] for r in sub])
                    a,v,f=arr.mean(axis=0)
                    g=np.array([r["gain_"+k] for r in sub])
                    delta=g.mean()
                    assert abs(gain(k,a,f)-delta)<1e-10
                    lo,hi=np.quantile(g[inds].mean(axis=1),[.025,.975])
                    out.append(dict(group=group,method=meth,R=rate,n=n,metric=k,
                         FlowMoDL=a,B8F=v,F3=f,gain=delta,gain_pct=100*delta/a if a else None,
                         wins=int((g>0).sum()),ties=int((g==0).sum()),median_gain=median(g),
                         paired_lo=lo,paired_hi=hi,
                         loo_min=(g.sum()-g.max())/(n-1),loo_max=(g.sum()-g.min())/(n-1),
                         B8F_vs_Flow=gain(k,a,v),F3_vs_B8F=gain(k,v,f)))
    write(guard.check(P/"summary.csv"),out)
    return out

def brief(out):
    for x in out:
        if x['R']!='all' or not (x['metric']=='relerr' or (
            x['group']=='all14' and x['method']=='all')):
            continue
        print(x["group"],x["method"],x["metric"],' '.join(f"{x[k]:.8f}" for k in
              ("FlowMoDL","B8F","F3","gain","gain_pct","paired_lo","paired_hi")),x["wins"],"of",x["n"])

def summarize(P: Path, guard):
    data=gather(P, guard)
    out=report(paired(data, P, guard), P, guard)
    brief(out)
    guard.json(P/"audit.json", dict(scans=len(CASES),paired_inputs=len(data)//3,
        outputs=len(data),replays=sum(bool(r["prior_maxdiff"]) for r in data),
        max_replay_error=max(float(r["prior_maxdiff"] or 0) for r in data),
        all_14_native_equal=True,original=js(P/"D01.json")["signature"]["original"],
        f3=js(P/"D01.json")["signature"]["f3"],
        source_sha=js(P/"D01.json")["signature"]["code"],summary_sha=sha(P/"summary.csv")))
