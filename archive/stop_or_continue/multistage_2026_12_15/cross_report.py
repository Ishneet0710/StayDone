"""Apply the webcam demonstration scorer to simulator measurements. No controller changes."""
from pathlib import Path
import json
import numpy as np
from cases import HERE,TARGETS
from verify_model import stats
from roboeval_timing import write_json


def summarize(folder):
    data=json.loads((folder/"sim_camera.json").read_text())
    trials=json.loads((folder/"trials.json").read_text())
    refs=json.loads((HERE/"sim_examples.json").read_text())
    with np.load(folder/"features.npz") as f:
        if f["tags"].tolist()!=[r["tag"] for r in trials]:
            raise ValueError("Index mismatch")
        peak=f["motion"][:,0,0].max((1,2))
    rows=[]
    for task in TARGETS:
        examples=[r["tag"] for r in trials if r["task"]==task and r["split"]=="train" and r["held"]]
        cal=[r["tag"] for r in trials if r["task"]==task and r["split"]=="calibration" and r["held"]]
        if refs[task]!=dict(ref=examples[:5],cal=cal):
            raise ValueError(task)
        caps={k:max(peak[i] for i,r in enumerate(trials) if r["tag"] in refs_)
              for k,refs_ in [("five",examples[:5]),("all",examples)]}
        for i,r in enumerate(trials):
            if r["task"]!=task or r["split"]!="fresh":
                continue
            decisions={"motion_"+n:bool(peak[i]<=cap) for n,cap in caps.items()}
            for method,d in data[task].items():
                if d["cutoff"]!=min(d["values"][tag][3] for tag in cal):
                    raise ValueError("Incorrect calibration "+method)
                x=np.array(d["values"][r["tag"]])>=d["cutoff"]
                for j,t in enumerate(("initial","0","5","10","20")):
                    decisions[method+"_"+t]=bool(x[j])
                decisions[method+"_two"]=bool(x[2] and x[3])
            for rule in ("five","all"):
                for mode in ("10","two"):
                    decisions[f"joint_{rule}_{mode}"]=decisions["motion_"+rule] and decisions["dino_local_"+mode]
            rows.append(dict(tag=r["tag"],task=task,held=r["held"],at_stop=r["at_stop"],decisions=decisions))
    if len(rows)!=64:
        raise ValueError("Unexpected sample size")
    groups={}
    for g in ["all",*TARGETS]:
        q=[r for r in rows if g=="all" or g==r["task"]]
        y=np.array([r["held"] for r in q])
        z=np.array([r["at_stop"] for r in q])
        groups[g]={k:stats(np.array([r["decisions"][k] for r in q]),y,z) for k in q[0]["decisions"]}
    return dict(groups=groups,decisions=rows)


if __name__=="__main__":
    d=HERE/"evidence"
    report=summarize(d)
    write_json(d/"cross.json",report)
    for name in report["groups"]["all"]:
        if name.endswith(("_10","_two")) or name.startswith(("motion","dino_local_")):
            print(name,[(v[name]["bad_approved"],v[name]["good_rejected"]) for v in report["groups"].values()])
