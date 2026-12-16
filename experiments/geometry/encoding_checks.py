"""Decompose the pre-CG complex difference error against the reference encoding."""
import csv
import math
import torch
from pilot import Pilot, ROOT, write_csv, make_sense_ops
from experiments.geometry.evaluate import heads, predictions, norm2, gain, energy_ratio, Queries, flat, diff, METHODS


@torch.no_grad()
def main():
    p=Pilot(torch.device("cuda:0"))
    nets=heads(p)
    with (ROOT/"geometry.csv").open(encoding="utf-8-sig") as f:
        previous={(int(r["window"]),r["method"],int(r["R"]),r["head"]):float(r["Gdiff"])
                  for r in csv.DictReader(f)}
    rows=[]
    for i,j in p.examples("dev"):
        b=p.batch(i,j)
        y,m,c,_=b["inputs"]
        f,_=make_sense_ops(c,decouple_readout=True)
        z=p.prior(i,j,b)["z"]
        a=Queries(y,m,f(z),b["venc"],p.meta[i])
        out,_=predictions(a,nets,METHODS,2026+100000*i+1000*j)
        gt=flat(b["full"])[a.ids]
        t=gt-a.k[a.ids]
        d=diff(t)
        power=[norm2(x) for x in diff(gt).unbind(1)]
        base=[norm2(x) for x in d.unbind(1)]
        for k in METHODS:
            corrected=diff(t-out[k][a.ids])
            assert math.isclose(gain(norm2(corrected),norm2(d)),
                                previous[i,b["method"],int(b["R"]),k],abs_tol=1e-7)
            for e,x in enumerate(corrected.unbind(1)):
                err=norm2(x)
                before=energy_ratio(base[e],power[e])
                after=energy_ratio(err,power[e])
                rows.append(dict(window=i,method=b["method"],R=int(b["R"]),head=k,encoding=e+1,
                                 baseline_nrmse=math.sqrt(before) if before is not None else None,
                                 head_nrmse=math.sqrt(after) if after is not None else None,
                                 Gdiff=gain(err,base[e])))
        if j==5:
            print(i,"verified",len(rows),"rows",flush=True)
    write_csv(ROOT/"encoding_gains.csv",rows)


if __name__=="__main__":
    main()
