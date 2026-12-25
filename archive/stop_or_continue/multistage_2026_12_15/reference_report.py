"""Cross-policy reference experiment. Calibrate to the lowest score of nine reference successes."""
import argparse
import json
from pathlib import Path
import numpy as np
from recorded_report import GROUPS,evaluate
from roboeval_timing import write_json


def summarize(root):
    data={g:json.loads((root/(g+".json")).read_text()) for g in GROUPS}
    preds={j:json.loads((root/(j+"_terminal.json")).read_text())["values"] for j in ("rbm","top")}
    by_id={r["id"]:r for rows in data.values() for r in rows}
    with np.load(root/"similarity.npz") as f:
        keys=f["names"].tolist()
        sims={k:f[k] for k in ("rgb","dino","global_dino")}
    if len(keys)!=100 or set(keys)!=set(by_id) or any(set(v)!=set(keys) for v in preds.values()):
        raise ValueError("Mismatched terminal IDs")
    good=np.array([by_id[k]["human_outcome"]=="success" for k in keys])
    report={}
    for task in ("cups","drawer"):
        src=np.array([k.startswith(task+"-pi05-") for k in keys])
        dst=np.array([k.startswith(task+"-gr00t-") for k in keys])
        ids=np.random.default_rng(8600000).permutation(np.flatnonzero(src & good))
        ref,cal=ids[:5],ids[5:14]
        if len(cal)!=9 or src.sum()!=25 or dst.sum()!=25:
            raise ValueError(task)
        take=src.copy()
        take[ids[:14]]=False
        batches={"pi05":take,"gr00t":dst}
        rows={g:{} for g in batches}
        cue=np.array([by_id[k]["cue" if task=="cups" else "second"] is not None for k in keys])
        first=np.array([by_id[k]["cue"] is not None for k in keys])
        for g,m in batches.items():
            rows[g]["motor"]=evaluate(good[m],cue[m])
            rows[g]["first"]=evaluate(good[m],first[m])
        scores={j:x[:,ref].mean(1) for j,x in sims.items()}
        scores.update({j:np.array([x[k][0] for k in keys]) for j,x in preds.items()})
        cuts={}
        for name,x in scores.items():
            if not np.isfinite(x).all():
                raise ValueError(name)
            cuts[name]=float(x[cal].min())
            for g,m in batches.items():
                rows[g][name]=evaluate(good[m],x[m]>=cuts[name],x[m])
        report[task]=dict(references=[keys[i] for i in ref],calibration=[keys[i] for i in cal],
                          thresholds=cuts,groups=rows)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=summarize(a.results)
    for task,r in report.items():
        for g,ms in r["groups"].items():
            print(task,g,"good / bad accepted",{k:(v["kept_good"],v["accepted_bad"]) for k,v in ms.items()})
    write_json(a.output,report)
