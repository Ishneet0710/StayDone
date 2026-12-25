"""Offline terminal approval by group. Only the pi0.5 development trials set thresholds."""
from pathlib import Path
import argparse
import json
import numpy as np
from roboeval_timing import write_json

GROUPS=("cups-pi05","drawer-pi05","cups-gr00t","drawer-gr00t")


def calibrate(x,y):
    if y.all() or not y.any() or not np.isfinite(x).all():
        raise ValueError("Need both outcomes")
    candidates=[np.nextafter(x.max(),np.inf),*np.unique(x)[::-1]]
    def correct(t):
        return int((x[y]>=t).sum())*int((~y).sum())+int((x[~y]<t).sum())*int(y.sum())
    return float(max(candidates,key=correct))


def evaluate(y,passed,x=None):
    a=None
    if x is not None and y.any() and not y.all():
        diff=x[y,None]-x[~y]
        a=float(((diff>0)+.5*(diff==0)).mean())
    return dict(total=int(len(y)),success=int(y.sum()),kept_good=int((y & passed).sum()),
                accepted_bad=int((~y & passed).sum()),rejected_good=int((y & ~passed).sum()),
                rejected_bad=int((~y & ~passed).sum()),auc=a)


def summarize(root):
    prompt=json.loads((root/"prompts.json").read_text())
    data={g:json.loads((root/(g+".json")).read_text()) for g in GROUPS}
    expected={f"{g}-{i:03d}" for g in GROUPS for i in range(1,26)}
    readings={}
    for judge in ["rbm","top"]:
        v=json.loads((root/(judge+"_terminal.json")).read_text())
        if v["model"]!=judge or v["prompts"]!=prompt or set(v["values"])!=expected:
            raise ValueError(f"Wrong inputs {judge}")
        readings[judge]=v["values"]
    report={}
    for g,episodes in data.items():
        task,policy=g.split("-")
        if [r["id"] for r in episodes]!=[f"{g}-{i:03d}" for i in range(1,26)]:
            raise ValueError(g)
        y=np.array([r["human_outcome"]=="success" for r in episodes])
        first=np.array([r["cue"] is not None for r in episodes])
        cue=first if task=="cups" else np.array([r["second"] is not None for r in episodes])
        milestone=np.array([any(r["subtasks"][i] for i in (("3","4") if task=="cups" else ("3",))) for r in episodes])
        tables={"accept_all":evaluate(y,np.ones_like(y)),"first_open":evaluate(y,first),
                "motor":evaluate(y,cue),"annotation_milestone_only":evaluate(y,milestone)}
        for judge,preds in readings.items():
            values=np.array([preds[r["id"]] for r in episodes])
            source=data[task+"-pi05"]
            ref=np.array([preds[r["id"]] for r in source])
            ref_y=np.array([r["human_outcome"]=="success" for r in source])
            for name,index in [("full",0),("partial",1),("difference",None)]:
                fn=lambda x: x[:,index] if index is not None else x[:,0]-x[:,1]
                x=fn(values)
                cut=calibrate(fn(ref),ref_y)
                passed=x>=cut
                tables[judge+"_"+name]=dict(**evaluate(y,passed,x),cut=cut)
                if name=="full":
                    tables[judge+"_motor"]=evaluate(y,passed & cue)
                    tables[judge+"_default"]=evaluate(y,x>=(.5 if judge=="rbm" else 0))
                    tables[judge+"_milestones"]=evaluate(y[milestone],passed[milestone],x[milestone])
        report[g]=tables
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=summarize(a.results)
    for g,rows in report.items():
        print(g)
        for k,v in rows.items():
            print(k,v["kept_good"],v["accepted_bad"],v["auc"])
    write_json(a.output,report)
