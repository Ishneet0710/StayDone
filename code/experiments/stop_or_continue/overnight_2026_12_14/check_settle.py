"""Separate outcome judgment from physical success. Keep the same 64 attempts at every time."""
import argparse
import json
from pathlib import Path
import numpy as np

from study import HERE, load_rows
from roboeval_timing import read_jsonl, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    root=args.runs/("sd850-settle-"+(HERE/"settle.id").read_text().strip())
    data=json.loads((root/"settle.json").read_text())
    trials=data["records"]
    times=data["times"]
    rows=[r for r in load_rows(args.runs) if r["split"]=="fresh"]
    decisions={(r["tag"],r["method"]):r for r in read_jsonl(args.output/"decisions.jsonl")}
    thresholds=json.loads((args.output/"comparison.json").read_text())["thresholds"]
    if len(trials)!=64 or times!=[0,5,20,100]:
        raise ValueError("Incomplete hold observations")
    methods=sorted(k for k in next(iter(trials.values())) if k.startswith(("seen_","heldout_")))
    errors, scene_results = [], []
    for row in rows:
        tag = row["tag"]
        trial = trials[tag]
        t=row["rules"]["fixed"]
        b=row["holds"][str(t)]
        if (trial["step"]!=t or trial["hold"]!=b["hold"] or trial["end"]!=b["end"] or trial["tag"]!=tag):
            raise ValueError(f"Replay mismatch {tag}")
        errors.append(trial["rgb_mae"])
        for method in methods:
            setting,head=method.split("_",1)
            acc=thresholds["all" if setting=="seen" else row["task"]][head]["accept"]
            if [v>=acc for v in trial[method]["scores"]] != trial[method]["keeps"]:
                raise ValueError("Judgment thresholds changed")
            stale=decisions[tag,method]["fixed"]["keep"]
            scene_results.append(dict(tag=tag,method=method,held=b["end"],at_stop=b["pred_at_stop"],
                                      keeps=[stale,*trial[method]["keeps"]]))
    report={}
    for method in methods:
        batch=[r for r in scene_results if r["method"]==method]
        report[method]={}
        for i,k in enumerate(["cached",*map(str,times)]):
            wrong = [r["tag"] for r in batch if r["keeps"][i] and not r["held"]]
            missed = [r["tag"] for r in batch if not r["keeps"][i] and r["held"]]
            report[method][k]=dict(wrong_keeps=len(wrong),rejected_successes=len(missed),
                                  accepted=sum(r["keeps"][i] for r in batch),
                                  accepted_failures=wrong)
        print(method,[(v["wrong_keeps"],v["rejected_successes"]) for v in report[method].values()])
    print("First aligned camera difference", np.mean(errors), np.max(errors))
    write_json(args.output/"settling.json",dict(results=report,
               mean_rgb_mae=float(np.mean(errors)),max_scene_rgb_mae=max(errors)))


if __name__=="__main__":
    main()
