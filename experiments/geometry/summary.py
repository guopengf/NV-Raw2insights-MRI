"""Build paired, scan-weighted tables. Conditions and mean denominators are kept separate."""
import csv
from statistics import mean
from pathlib import Path
import math
from pilot import ROOT, GUARD, read, write_csv, sha256
from experiments.geometry.evaluate import decide

METHODS=("gaussian","uih")


def rows(name):
    with (ROOT/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(records,study,names,fields,meta):
    scans=sorted(set(int(x["window"]) for x in records))
    assert len(scans)==5 and len(records)==5*3*len(names)*2
    result=[]
    paired=[]
    for m in METHODS:
        for rate in ("all","30","40","50"):
            def values(i,k):
                current=[r for r in records if int(r["window"])==i and r["name"]==k
                         and r["method"]==m and (rate=="all" or r["R"]==rate)]
                assert sorted(x["R"] for x in current)==(["30","40","50"] if rate=="all" else [rate])
                for r in current:
                    assert len({x["mask"] for x in records if x["window"]==r["window"]
                                and x["R"]==r["R"] and x["method"]==m})==1
                return {f:mean(float(x[f]) for x in current) for f in fields}
            for k in names:
                total=[]
                for n,i in enumerate(scans):
                    v=values(i,k)
                    base=values(i,"velocity")
                    assert all(math.isfinite(x) for x in v.values())
                    common=dict(protocol=study,method=m,R=rate,name=k)
                    row=dict(**common,scan=n+1,region=meta[i]["id"].split("_")[-1],**v,
                             **{"delta_"+f:v[f]-base[f] for f in fields})
                    total.append(row)
                    paired.append(row)
                out=dict(**common,n_scans=5)
                for f in fields:
                    out[f]=mean(r[f] for r in total)
                    out["delta_"+f]=mean(r["delta_"+f] for r in total)
                    out["lower_"+f]=sum(r["delta_"+f]<0 for r in total)
                result.append(out)
    write_csv(ROOT/(study+"_paired.csv"),paired)
    write_csv(ROOT/(study+"_means.csv"),result)
    return result,paired


def summarize():
    plan=read(ROOT/"design.json")
    gate=read(ROOT/"gate.json")
    win=gate["winner"]
    assert win==decide(gate["stats"],plan)
    setup=read(ROOT/"head_training.json")
    history=rows("head_training.csv")
    assert len(history)==180 and len({x["points"] for x in history})==180
    assert setup["base"]==plan["references"]["velocity"]
    assert all(n==4448 for n in setup["params"].values())
    assert all(x["zero"] for x in read(ROOT/"head_checks.json").values())
    assert read(ROOT/"priors/complete.json")["count"]==210
    assert all(v["unchanged"] for v in read(ROOT/"d_diagnostics.json")["models"].values())
    meta=read(ROOT/"paired/windows.json")
    stats=[{k:v for k,v in x.items() if k!="per_scan"} for x in gate["stats"]]
    write_csv(ROOT/"geometry_means.csv",stats)
    if win is None:
        print("No trained head passed the development gate")
        return
    g=rows("geometry.csv")
    e=rows("endpoints.csv")
    assert len(g)==len(e)==120
    assert read(ROOT/"endpoints.json")["exact_replay"]
    assert {(x["window"],x["R"],x["method"],x["mask"]) for x in e}=={
           (x["window"],x["R"],x["method"],x["mask"]) for x in g}
    fields=["relerr","ang_deg","nrmse","dc","phase_mae","seconds"]
    em,ep=table(e,"window",("teacher","velocity","index_T",win),fields,meta)
    all_tables=em
    if (ROOT/"waveform.json").is_file():
        w=rows("waveform.csv")
        traces=rows("traces.csv")
        for x in w:
            curve=[r for r in traces if all(r[k]==x[k] for k in ("method","R","name","window"))]
            assert [int(r["t"]) for r in curve]==list(range(int(x["T"])))
            assert max(float(r["pred"]) for r in curve)==float(x["peak_pred"])
        wm,wp=table(w,"timeline",("velocity",win),
                    ["relerr","ang_deg","peak_abs","peak_frame_abs","waveform_nrmse"],meta)
        all_tables=em+wm
        sensitivity=[]
        for m in METHODS:
            subset=[v for v in wp if v["name"]==win and v["R"]=="all" and v["method"]==m]
            assert len(subset)==5
            for excluded in subset:
                keep=[x for x in subset if x["scan"]!=excluded["scan"]]
                sensitivity.append(dict(method=m,excluded_scan=excluded["scan"],region=excluded["region"],
                                        **{k:mean(x[k] for x in keep) for k in (
                                            "delta_relerr","delta_ang_deg","delta_peak_abs")}))
        write_csv(ROOT/"timeline_leave_one_out.csv",sensitivity)
    for r in all_tables:
        if r["R"]=="all":
            print(r["protocol"],r["method"],r["name"],*(round(r[k],7) for k in ("relerr","ang_deg")),
                  "vs B8F",round(r["delta_relerr"],7),r["lower_relerr"],"lower of five",
                  "peak",round(r["peak_abs"],5) if "peak_abs" in r else "n/a")
    from plot_paired import plot
    plot(stats,ep,win)
    GUARD.json(ROOT/"integrity.json",dict(complete_timeline=any(r["protocol"]=="timeline" for r in all_tables),
               source={p.name:sha256(p) for p in Path(__file__).parent.glob("*.py")},
               results={p.name:sha256(p) for p in ROOT.glob("*.csv")}))


if __name__=="__main__":
    summarize()
