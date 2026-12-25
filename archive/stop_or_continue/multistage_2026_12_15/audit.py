"""Scene-level effects, stop checks and source calibration invariance."""
import argparse
import json
from pathlib import Path
import numpy as np
from compare import BASE
from cases import TARGETS
from readout import read_rows
from roboeval_timing import write_json


def paired(decisions,a,b):
    delta=[]
    for t in TARGETS:
        delta.append([int(x["obs"][a]["ok"])-int(x["obs"][b]["ok"]) for x in decisions if x["task"]==t])
    x=np.asarray(delta)
    rng=np.random.default_rng(8600000)
    boot=np.stack([rng.choice(group,size=(10000,16)) for group in x]).mean(axis=(0,2))
    return dict(first=a,second=b,wins=int((x>0).sum()),losses=int((x<0).sum()),difference=float(x.mean()),
                percentile95=np.quantile(boot,[.025,.975]).tolist())


def summarize(root,results):
    source=json.loads((results/"source_settings.json").read_text())
    data={}
    for name in ("compare","scripted"):
        rows=read_rows(root,scripted=name=="scripted")
        report=json.loads((results/(name+".json")).read_text())
        for task,s in report["settings"].items():
            for split in ("known","omitted"):
                for k in ("top","top_two"):
                    s[split]["thresholds"].pop(k,None)
            if source[task]!=s:
                raise ValueError(f"Different from frozen source-only settings {task} {name}")
        target=[r for r in rows if r["split"]=="fresh"]
        if [r["tag"] for r in target]!=[d["tag"] for d in report["decisions"]]:
            raise ValueError("Missing scene")
        states=[]
        for r,d in zip(target,report["decisions"]):
            early=r["holds"][str(r["rules"]["cap_4"])]
            if early["forced_failure"]:
                raise ValueError("Expected early proposal")
            states.append(dict(tag=r["tag"],success_at_stop=early["pred_at_stop"],final=early["end"],
                    first_success_in_hold=early["hold"].find("1")+1 if "1" in early["hold"] else None,
                    deadline=d["obs"]["deadline"]["ok"],any_sampled=d["best_any"]))
        data[name]=dict(source_settings_match=True,distinct_initial_images=len({r["start_frame"] for r in rows}),
             source_branches=sum(len(r["holds"]) for r in rows if r["split"]!="fresh"),
             target_branches=sum(len(r["holds"]) for r in target),
             target_forced=sum(b["forced_failure"] for r in target for b in r["holds"].values()),
             comparisons=[paired(report["decisions"],a,b) for a,b in [
                ("cap_4",BASE),("cap_4","deadline"),("cap_4","historical"),
                ("first_guard_or_half","cap_4"),("first_guard_or_task_timer","cap_4"),
                ("omitted_advantage",BASE),("omitted_advantage","manual_wait"),
                ("known_advantage","manual_wait"),("omitted_advantage","cap_4")]],cap_4=states)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    write_json(a.output,summarize(a.runs,a.results))
