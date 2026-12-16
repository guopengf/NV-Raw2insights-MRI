"""Balanced R/scan summaries, including the prespecified robustness checks."""
import csv
import math
from statistics import mean

from f_quick import OUT
from pilot import ROOT, GUARD, read, write_csv

MODELS = ("velocity","grid","F1","F2","F3")
METHODS = ("gaussian","uih")
COMMON = ("relerr","ang_deg")
FIELDS = dict(windows=COMMON+("nrmse","phase_mae","dc","G","Gdiff","G1","G2","G3",
                             "Gadj","Glow","Ghigh","head_seconds"),
              waveform=COMMON+("peak_abs","peak_frame_abs","waveform_nrmse"))


def summary(protocol):
    records = read(ROOT/"paired/windows.json")
    shapes = read(ROOT/"design.json")["shapes"]
    train = [shapes[x["id"]] for x in records if x["role"]=="train"]
    scans = [i for i,x in enumerate(records) if x["role"]=="dev"]
    assert len(scans)==5 and len(train)==18
    mapping = {}
    with (OUT/(protocol+".csv")).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = (int(r["window"]),r["method"],int(r["R"]),r["name"])
            if key in mapping:
                raise ValueError("Duplicate paired record")
            mapping[key] = r
    assert len(mapping) == read(OUT/(protocol+".json"))["rows"] == 150
    per_scan, averages = [], []
    for method in METHODS:
        for rate in ("all",30,40,50):
            rates = (30,40,50) if rate=="all" else (rate,)
            for name in MODELS:
                group = []
                common = dict(protocol=protocol,method=method,name=name,R=rate)
                for n,i in enumerate(scans,1):
                    sample = [mapping[i,method,r,name] for r in rates]
                    base = [mapping[i,method,r,"velocity"] for r in rates]
                    assert all(x["mask"]==y["mask"] for x,y in zip(sample,base))
                    size = shapes[records[i]["id"]]
                    row = dict(**common,scan=n,region=records[i]["id"].split("_")[-1],T=size[1],
                               Z=size[3],Y=size[4],new_T=size[1] not in {s[1] for s in train},
                               new_grid=tuple(size[3:5]) not in {tuple(s[3:5]) for s in train})
                    for field in FIELDS[protocol]:
                        row[field] = mean(float(v[field]) for v in sample)
                        assert math.isfinite(row[field])
                        row["delta_"+field] = row[field] - mean(float(v[field]) for v in base)
                    group.append(row)
                    per_scan.append(row)
                result = dict(**common,scans=len(group))
                for f in FIELDS[protocol]:
                    result[f] = mean(v[f] for v in group)
                    result["delta_"+f] = mean(v["delta_"+f] for v in group)
                    result["lower_"+f] = sum(v["delta_"+f]<0 for v in group)
                averages.append(result)
    write_csv(OUT/(protocol+"_paired.csv"),per_scan)
    write_csv(OUT/(protocol+"_means.csv"),averages)
    return {(r["method"],r["name"]):r for r in averages if r["R"]=="all"},per_scan


def main():
    windows,_ = summary("windows")
    waves,paired = summary("waveform")
    validation = {}
    sensitivity = []
    for name in MODELS:
        for method in METHODS:
            scans = [r for r in paired if r["R"]=="all" and r["method"]==method and r["name"]==name]
            for skip in range(1,6):
                keep = [r for r in scans if r["scan"]!=skip]
                sensitivity.append(dict(method=method,name=name,excluded_scan=skip,
                    **{k:mean(r[k] for r in keep) for k in ("delta_relerr","delta_peak_abs","delta_ang_deg")}))
        if name.startswith("F"):
            validation[name] = dict(
                both_speed=all(waves[m,name]["delta_relerr"]<0 for m in METHODS),
                gaussian_difference=windows["gaussian",name]["Gdiff"]>0,
                peak=all(waves[m,name]["delta_peak_abs"]<=0 for m in METHODS),
                angle=all(waves[m,name]["delta_ang_deg"]<=0 for m in METHODS),
                all_gaussian_subsets=all(x["delta_relerr"]<0 for x in sensitivity
                                         if x["name"]==name and x["method"]=="gaussian"),
            )
        for m in METHODS:
            print(m,name," ".join(f"{waves[m,name][k]:.8f}" for k in
                  ("relerr","ang_deg","peak_abs","waveform_nrmse","delta_relerr","lower_relerr")))
    write_csv(OUT/"leave_one_out.csv",sensitivity)
    passed = [k for k,v in validation.items() if all(v.values())]
    choice = min(passed,key=lambda k:waves["gaussian",k]["relerr"]) if passed else "velocity"
    GUARD.json(OUT/"decision.json",dict(checks=validation,passed=passed,selected=choice,
               protocol=read(OUT/"design.json")["protocol"]["decision"]))
    print("Selected",choice)


if __name__=="__main__":
    main()
