"""Exploratory check on the 850 recordings. The 860 stacking maps and 850 outcomes were known."""
import argparse
from pathlib import Path
import json
import gzip
import numpy as np
from cases import HERE
from roboeval_timing import write_json


def export(root,dest):
    old=HERE.parent/"overnight_2026_12_14"
    name="sd850-settle-"+(old/"settle.id").read_text().strip()
    with gzip.open(old/"results"/"records.json.gz") as f:
        raw=json.load(f)
    trials=raw[name+"/settle.json"]["records"]
    ref={x["tag"]:x for k,x in raw.items() if k.startswith("sd850-holds-") and x["split"]=="fresh"}
    if len(trials)!=64 or set(trials)!=set(ref):
        raise ValueError("Mismatched archive")
    data=[]
    for tag,r in trials.items():
        match=ref[tag]
        b=match["holds"][str(r["step"])]
        if r["step"]!=match["rules"]["fixed"] or b["hold"]!=r["hold"] or r["end"]!=b["end"]:
            raise ValueError(tag)
        with np.load(root/name/"frames"/(tag+".npz")) as f:
            if f["t"].tolist()!=[0,5,20,100]:
                raise ValueError("Unexpected frame ticks")
            x=f["head"][:2].astype(float)
        tiles=np.abs(x[1]-x[0]).mean(0).reshape(32,8,32,8).mean((1,3))
        data.append(dict(tag=tag,task=match["task"],held=r["end"],at_stop=b["pred_at_stop"],
                         time=r["step"],peak=float(tiles.astype(np.float32).max())))
    write_json(dest/"earlier.json",data)


def summarize(dest):
    trials=json.loads((dest/"trials.json").read_text())
    with np.load(dest/"features.npz") as f:
        if f["tags"].tolist()!=[r["tag"] for r in trials]:
            raise ValueError("Incorrect episode order")
        for r,v in zip(trials,f["motion"][:,0,0].max((1,2)),strict=True):
            r["peak"]=float(v)
    src=[r for r in trials if r["split"]=="train" and r["held"]]
    out={}
    for label,batch in [("earlier",json.loads((dest/"earlier.json").read_text())),
                        ("discovery",[r for r in trials if r["split"]=="fresh"])]:
        tables={}
        for task in sorted({r["task"] for r in batch}):
            ref=sorted([r for r in src if r["task"]==task],key=lambda r:r["tag"])
            rows=[r for r in batch if r["task"]==task]
            if len(ref)<5 or len(rows)!=16:
                raise ValueError(task)
            groups=dict(all=("peak",ref),first5=("peak",ref[:5]),global_motion=("peak",src),
                        time=("time",ref))
            table={}
            for rule,(key,references) in groups.items():
                cap=max(r[key] for r in references)
                table[rule]=dict(ceiling=cap,nref=len(references),
                    bad=sum(not r["held"] for r in rows),good=sum(r["held"] for r in rows),
                    bad_approved=sum(r[key]<=cap and not r["held"] for r in rows),
                    good_rejected=sum(r[key]>cap and r["held"] for r in rows),
                    rejected=[r["tag"] for r in rows if r[key]>cap])
            tables[task]=table
        out[label]=tables
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path)
    p.add_argument("--dest",type=Path,default=HERE/"evidence")
    a=p.parse_args()
    if a.runs:
        export(a.runs,a.dest)
    report=summarize(a.dest)
    write_json(a.dest/"repeat.json",report)
    for split,group in report.items():
        for k,table in group.items():
            print(split,k,table["all"]["bad"],{b:(r["bad_approved"],r["good_rejected"]) for b,r in table.items()})
