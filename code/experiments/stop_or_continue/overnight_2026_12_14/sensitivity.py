"""Descriptive checks on first-hold outcomes, matched execution time and two-read rules."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from evaluate import get_reward, choose, calibrate, record, aggregate
from holds import TARGETS
from study import load_rows, points
from roboeval_timing import read_jsonl, write_json


def matched_time(rows, target_steps):
    """Interpolate expected success between adjacent grid timers, matching mean policy steps.

    Uses observed runtimes only to set the mixture. Outside the range, return no comparison.
    """
    ticks = [rows[0]["limit"]*k//10 for k in (2,3,4,5,6,8,10)]
    options = []
    for t in ticks:
        obs = [r["holds"][str(t)] for r in rows]
        options.append((float(np.mean([b["steps"] for b in obs])), t, sum(b["end"] for b in obs)))
    for (lo,t1,n1),(hi,t2,n2) in zip(options,options[1:]):
        if lo <= target_steps <= hi:
            w = (target_steps-lo)/(hi-lo) if hi > lo else 0
            return dict(timers=[t1,t2], later_fraction=w, expected_successes=n1+(n2-n1)*w)
    return None


def consecutive(rows, scores):
    smoothed = {}
    for row in rows:
        previous = None
        for t in row["timeline"]:
            key = (row["tag"],t)
            if key in scores:
                if previous is not None:
                    smoothed[key] = min(scores[key], previous)
                previous = scores[key]
    return smoothed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--judges",nargs="*",default=["robometer","topreward"])
    args = parser.parse_args()
    rows = load_rows(args.runs)
    result = read_jsonl(args.output/"decisions.jsonl")
    pts = list(points(rows))
    fresh = [r for r in rows if r["split"]=="fresh"]
    extra = []
    detail = {}
    for task in TARGETS:
        batch = [r for r in fresh if r["task"]==task]
        source = [r for r in rows if r["task"]==task and r["split"]=="train"]
        options = [batch[0]["limit"]*k//10 for k in (2,3,4,5,6,8,10)]
        timer = max(options,key=lambda t:sum(r["holds"][str(t)]["end"] for r in source))
        coverage = Counter(r["rules"]["fixed"] < r["limit"] for r in batch)
        detail[task] = dict(train_timer=timer,fixed_planned_before_limit=coverage[True],
                            first_success=sum("1" in r["predicates"] for r in batch),
                            oracle_grid_plus_cheap=sum(any(b["end"] for b in r["holds"].values()) for r in batch),
                            timer_or_guard_ceiling=sum(any(r["holds"][str(r["rules"][k])]["end"]
                                                         for k in ("timer","guarded")) for r in batch),
                            matched={})
        for r in batch:
            extra.append(record(r,"task_grid_timer",timer))
            extra.append(record(r,"fixed_next_frame",((r["rules"]["fixed"]+9)//10)*10))
        cal = [r for r in rows if r["split"]=="calibration" and r["task"]!=task]
        for judge in args.judges:
            raw = get_reward(args.runs,pts,judge)
            scores = dict(((p["tag"],p["t"]),v) for p,v in zip(pts,raw)
                          if p["split"]!="train" and p["grid"])
            twice = consecutive(cal+batch,scores)
            tau,_ = calibrate(cal,twice)
            detail[task][judge+"_two_threshold"] = tau
            for r in batch:
                extra.append(record(r,"heldout_"+judge+"_two",choose(r,twice,tau)))
        for name in sorted({x["method"] for x in result}):
            d = [x for x in result if x["task"]==task and x["method"]==name]
            detail[task]["matched"][name] = matched_time(batch,float(np.mean([x["steps"] for x in d])))
    labels = {s:dict(Counter(str(p["now"])+"->"+str(p["held"]) for p in pts
                             if p["grid"] and p["split"]==s)) for s in ("train","calibration","fresh")}
    extra_table = aggregate(extra)
    write_json(args.output/"sensitivity.json",dict(tasks=detail,labels=labels,other=extra_table))
    print(labels)
    for k,v in extra_table.items():
        print(k, v["all"])


if __name__=="__main__":
    main()
