"""Post-hoc. Exact averaging over all size-k subsets of 16 training scene IDs per task."""
import argparse
from pathlib import Path
from itertools import combinations
import numpy as np

from holds import HERE, TARGETS
from study import load_rows
from roboeval_timing import read_jsonl, write_json


def choices(y, steps, k, prefer_timer=False):
    subsets = np.array(list(combinations(range(len(y)), k)))
    # A one-success gap dominates all possible speed differences combined.
    utility = y[subsets].sum(1)*100000
    if not prefer_timer:
        utility -= steps[subsets].sum(1)
    # In the historical pair the timer comes first, which reproduces the locked tie rule.
    chosen = utility.argmax(axis=1)
    return np.bincount(chosen, minlength=y.shape[1])/len(chosen)


def compare(rows, task):
    train = [r for r in rows if r["task"]==task and r["split"]=="train"]
    fresh = [r for r in rows if r["task"]==task and r["split"]=="fresh"]
    archive = read_jsonl(HERE.parent/"results/release_history_2026-12-14/guard"/(task+".jsonl"))
    for a,r in zip(archive,train,strict=True):
        if (a["tag"],a["commands"],a["initial"]) != (r["tag"],r["commands"],r["initial"]):
            raise ValueError(r["tag"])
        for h in a["holds"].values():
            if not h["prefix_exact"]:
                raise ValueError(r["tag"])

    def matrices(batch, prior):
        y, elapsed = [], []
        for r,a in zip(batch,prior,strict=True):
            key = "rules" if r is a else "stops"
            obs = [r["holds"][str(r["limit"]*k//10)] for k in (2,3,4,5,6,8,10)]
            obs.extend(a["holds"][str(a[key][name])] for name in ("timer","guarded"))
            y.append([int(b["end"]) for b in obs])
            elapsed.append([b["steps"] for b in obs])
        return np.asarray(y), np.asarray(elapsed)
    tr, ts = matrices(train,archive)
    ev, es = matrices(fresh,fresh)
    res = {}
    for menu, indices in [("fractions",list(range(7))), ("fractions_and_guard",[*range(7),8]),
                          ("old_timer_and_guard",[7,8])]:
        res[menu] = {}
        for k in (1,2,4,8,16):
            p = choices(tr[:,indices],ts[:,indices],k,menu=="old_timer_and_guard")
            res[menu][str(k)] = dict(probabilities=p.tolist(),
                expected_successes=float(p@ev[:,indices].sum(0)), mean_steps=float(p@es[:,indices].mean(0)))
    return res


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    rows = load_rows(args.runs)
    results = {task:compare(rows,task) for task in TARGETS}
    for menu in results[next(iter(TARGETS))]:
        for k in ("1","2","4","8","16"):
            obs = [results[t][menu][k] for t in TARGETS]
            print(menu,k,round(sum(o['expected_successes'] for o in obs),2),
                  round(sum(o['mean_steps'] for o in obs)/4,2))
    write_json(args.output,results)
