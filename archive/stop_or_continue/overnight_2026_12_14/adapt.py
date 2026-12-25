"""Post-hoc score transfer and few-shot recalibration diagnostics. No weight updates."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np

from evaluate import calibrate, choose
from study import load_rows, points
from holds import TARGETS, HERE
from roboeval_timing import write_json


def outcomes(rows, scores, threshold):
    stops = [r["holds"][str(choose(r,scores,threshold))] for r in rows]
    return dict(success=sum(b["end"] for b in stops), steps=sum(b["steps"] for b in stops)/len(stops))


def calibrate_subsets(source, target, scores, k):
    # Only thresholds observed in the selected source subset, or the deadline-only rule.
    # Shorter executions break success ties, then prefer the higher score threshold.
    candidates = [sorted({scores[r["tag"],t] for t in r["timeline"] if (r["tag"],t) in scores})
                  for r in source]
    levels = [np.inf, *sorted(set().union(*candidates), reverse=True)]
    allowed = np.array([[np.isposinf(t) or t in vals for t in levels] for vals in candidates])
    value = np.array([[int(b["end"])*100000-b["steps"] for tau in levels
                       for b in [r["holds"][str(choose(r,scores,tau))]]] for r in source])
    expected = []
    for tau in levels:
        r = outcomes(target, scores, tau)
        expected.append([r["success"],r["steps"]])
    counts = np.zeros(len(levels),dtype=int)
    subsets = np.array(list(combinations(range(len(source)), k)))
    for start in range(0,len(subsets),256):
        indices = subsets[start:start+256]
        utilities = value[indices].sum(1)
        utilities[~allowed[indices].any(1)] = -10000000
        counts += np.bincount(utilities.argmax(1),minlength=len(levels))
    wins, time = counts@np.asarray(expected)/len(subsets)
    return dict(success=float(wins),steps=float(time))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    path=args.runs/("sd850-offset-"+(HERE/"offset.id").read_text().strip())
    rows=load_rows(args.runs)
    pts=list(points(rows))
    output={}
    for task in TARGETS:
        source=[r for r in rows if r["split"]=="calibration" and r["task"]!=task]
        adapt=[r for r in rows if r["split"]=="train" and r["task"]==task]
        fresh=[r for r in rows if r["split"]=="fresh" and r["task"]==task]
        original=json.loads((path/(task+".json")).read_text())
        for head,values in original.items():
            for mode in ["raw","delta"]:
                score=np.asarray(values["raw"])
                if mode=="delta":
                    score=score-np.asarray(values["early"])
                scores={(p["tag"],p["t"]):float(v) for p,v in zip(pts,score,strict=True) if p["grid"]}
                tau,_=calibrate(source,scores)
                best,_=calibrate(fresh,scores)
                out=dict(source=outcomes(fresh,scores,tau),
                         hindsight_threshold=outcomes(fresh,scores,best))
                for k in (1,2,4,8,16):
                    out[str(k)]=calibrate_subsets(adapt,fresh,scores,k)
                output.setdefault(head+"_"+mode,{})[task]=out
    for method,by_task in output.items():
        print(method)
        for condition in ["source","1","2","4","8","16","hindsight_threshold"]:
            trials=[table[condition] for table in by_task.values()]
            print(condition,round(sum(r["success"] for r in trials),2),
                  round(sum(r["steps"] for r in trials)/4,1), [round(r["success"],2) for r in trials])
    write_json(args.output,output)


if __name__=="__main__":
    main()
