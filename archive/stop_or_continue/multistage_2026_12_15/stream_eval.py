"""No control. Human trial outcomes are used only after visual scores are fixed."""
import json
import argparse
from pathlib import Path
import numpy as np
from cases import HERE
from roboeval_timing import write_json
from camera_verifier import CameraVerifier


def trigger(x,cut,consecutive):
    accepted=np.asarray(x)>=cut
    if len(accepted)<consecutive:
        return None,False
    hits=np.flatnonzero(np.convolve(accepted.astype(int),np.ones(consecutive,dtype=int),"valid")==consecutive)
    if not len(hits):
        return None,False
    first=int(hits[0]+consecutive-1)
    return first,bool(accepted[first:].all())


def counts(rows,rule):
    good=[r for r in rows if r["success"]]
    bad=[r for r in rows if not r["success"]]
    def accept(r):
        return r["tests"][rule]["frame"] is not None
    def reverse(r):
        return accept(r) and not r["tests"][rule]["persistent"]
    return dict(n=len(rows),good=len(good),bad=len(bad),
        good_alarms=sum(accept(r) for r in good),bad_alarms=sum(accept(r) for r in bad),
        reversed_good=sum(reverse(r) for r in good),reversed_bad=sum(reverse(r) for r in bad))


def read_task(task,directory):
    labels={r["id"]:r for policy in ("gr00t","pi05")
            for r in json.loads((HERE/"results"/(task+"-"+policy+".json")).read_text())}
    stream=json.loads((directory/(task+"_stream.json")).read_text())
    ref=json.loads((directory/"camera.json").read_text())[task]
    reserved=set(ref["reference"]+ref["calibration"])
    if len(reserved)!=14 or set(stream["scores"])!=set(labels) or len(labels)!=50:
        raise ValueError("Wrong trial set")
    model=CameraVerifier.load(directory/(task+"_model.npz"))
    if sorted(model.patches)!=sorted(ref["chosen"]["dino"]) or model.cutoff!=stream["thresholds"]["dino_local"]:
        raise ValueError("Detector differs from development model")
    methods={}
    for name,cut in stream["thresholds"].items():
        episodes=[]
        deltas=[]
        if name in ("dino_local","rgb_local"):
            target=ref["results"][name.split("_")[0]+"_final"]
            deltas.append(abs(cut-target["cut"]))
        for tag,item in stream["scores"].items():
            s=item[name]
            if name in ("dino_local","rgb_local"):
                deltas.append(abs(s["terminal"]-target["scores"][tag]))
            l=labels[tag]
            x=s["curve"]
            if len(x)!=len(range(0,l["frames"],15)) or not np.isfinite(x).all():
                raise ValueError("Irregular video sampling")
            if tag in reserved:
                continue
            tests={}
            for k in (1,2,3):
                ix,stay=trigger(x,cut,k)
                tests[str(k)]=dict(frame=ix*15 if ix is not None else None,persistent=stay)
            for field in ("terminal","jpeg_terminal","initial","last_sample"):
                val=x[-1] if field=="last_sample" else s[field]
                at={"terminal":l["frames"]-1,"jpeg_terminal":l["frames"]-1,"initial":0,"last_sample":(len(x)-1)*15}
                tests[field]=dict(frame=at[field] if val>=cut else None,persistent=True)
            episodes.append(dict(tag=tag,success=l["human_outcome"]=="success",drop=bool(l["subtasks"]["3"]),
                frames=l["frames"],tests=tests))
        groups={p:[r for r in episodes if "-"+p+"-" in r["tag"]] for p in ("pi05","gr00t")}
        if task=="drawer":
            groups["gr00t_after_drop"]=[r for r in groups["gr00t"] if r["drop"]]
        methods[name]=dict(cut=cut,max_score_drift=max(deltas) if deltas else None,
           groups={g:{rule:counts(rows,rule) for rule in tests} for g,rows in groups.items()},
           episodes=episodes)
    return dict(device=stream["device"],methods=methods,
                frames=sum(len(s["dino_local"]["curve"]) for s in stream["scores"].values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=HERE/"evidence")
    p.add_argument("--output",type=Path,default=HERE/"evidence/stream.json")
    p.add_argument("--tasks",nargs="+",default=["drawer","cups"])
    args=p.parse_args()
    result={task:read_task(task,args.input) for task in args.tasks}
    for task,r in result.items():
        print(task,r["frames"])
        for method,m in r["methods"].items():
            print(method,m["max_score_drift"])
            for group in ("pi05","gr00t"):
                d=m["groups"][group]
                print(group,[(k,d[k]["good_alarms"],d[k]["bad_alarms"],d[k]["reversed_good"])
                             for k in ("terminal","jpeg_terminal","1","2","3","last_sample")])
    write_json(args.output,result)
