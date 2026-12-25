"""Train source-only continuation gates. Requires saved features and paired simulator branches."""
import argparse
import hashlib
import json
import numpy as np
from pathlib import Path
from cases import (HERE,SOURCES,TARGETS,SPLITS,PROMPTS,rules,times,decision_steps)
from visual import frame_pair
from roboeval_timing import write_json


def load_table(name):
    return dict(line.split() for line in (HERE/name).read_text().splitlines())


def folder(root,prefix,job):
    return root/f"sd860-{prefix}-{job}"


def verify(r,task,split,seed):
    if (r["task"],r["seed"],r["split"],r["limit"],r["tag"])!=(task,seed,split,SOURCES[task][1],f"{task}_{seed}_r0"):
        raise ValueError("Bad episode metadata")
    cmds=r["commands"]
    options=rules(task,cmds)
    if (options!=r["rules"] or len(cmds)!=len(r["predicates"])
            or times(options)!=sorted(map(int,r["holds"]))):
        raise ValueError(f"Rule mismatch {r['tag']}")
    for k,b in r["holds"].items():
        if (not b["prefix_exact"] or b["initial_fingerprint"]!=r["initial"]
              or b["steps"]!=min(len(cmds),int(k)) or b["planned_stop"]!=int(k)
              or b["pred_at_stop"]!=(r["predicates"][b["steps"]-1]=="1")):
            raise ValueError(f"Prefix mismatch {r['tag']} {k}")
        if b["forced_failure"]:
            if b["end"] or b["all_hold"] or b["steps"]!=len(cmds):
                raise ValueError("Bad failure")
        elif (not b["checkpoint_fingerprint"] or len(b["hold"])!=100 or b["end"]!=(b["hold"][-1]=="1")
              or b["all_hold"]!=("0" not in b["hold"])):
            raise ValueError("Bad hold")


def read_rows(root,source_only=False,scripted=False):
    src=load_table("source.tsv")
    jobs=load_table("next.tsv")
    visual=(HERE/"source_visual.id").read_text().strip()
    rows=[]
    images=set()
    for split,(first,n) in SPLITS.items():
        if source_only and split=="fresh":
            continue
        for task in (TARGETS if split=="fresh" else SOURCES):
            for seed in range(first,first+n):
                tag=f"{task}_{seed}_r0"
                branch=jobs["branch"] if split=="fresh" else src[str(seed%2)]
                r=json.loads((folder(root,"branch",branch)/(tag+".json")).read_text())
                loc=folder(root,"visual",jobs["rbm"] if split=="fresh" else visual)
                if scripted and split=="fresh":
                    path=folder(root,"script",(HERE/"script.id").read_text().strip())
                    ctrl=json.loads((path/"branches"/(tag+".json")).read_text())
                    if any(ctrl[k]!=r[k] for k in ("initial","positions")):
                        raise ValueError(f"Controller resets differ {tag}")
                    r=ctrl
                    loc=folder(root,"rescore",(HERE/"rescore.id").read_text().strip())/"visual"
                verify(r,task,split,seed)
                q=json.loads((loc/(tag+".json")).read_text())
                if (q["split"]!=split or q["tag"]!=tag or q["model"]!="rbm" or q["action_digest"]!=r["action_digest"]
                    or q["scores"]["goal"]["prompt"]!=PROMPTS[task]):
                    raise ValueError(f"Feature alignment {tag}")
                if q["start_frame"] in images:
                    raise ValueError(f"Repeated first head camera frame {tag}")
                images.add(q["start_frame"])
                r.update(scores=q["scores"],start_frame=q["start_frame"],folder=loc)
                rows.append(r)
    return rows


def commands_at(commands,t,limit):
    c=np.asarray(commands[:t],float)
    if len(c)!=t or not np.isin(c,(0,1)).all():
        raise ValueError("Invalid motor prefix")
    edge=np.diff(c,axis=0)
    return np.r_[t/limit,t/200,c[-1],c[-20:].mean(0),c.mean(0),
                 (edge[-20:]<0).sum(0),(edge[-20:]>0).sum(0),
                 np.minimum((edge<0).sum(0),3),np.minimum((edge>0).sum(0),3)]


def extract(rows):
    points=[]
    for r in rows:
        tag=r["tag"]
        decisions=decision_steps(r["rules"]) if r["split"]=="train" else [r["rules"]["first_guard_or_120"]]
        for goal,source in r["scores"].items():
            if r["split"]=="train" and goal!="goal":
                continue
            use=[t for t in decisions if t>=10 and not r["holds"][str(t)]["forced_failure"]]
            if not use:
                continue
            with np.load(r["folder"]/(tag+"-"+goal+".npz")) as f:
                feats=dict(zip(f["idx"],f["feat"],strict=True))
            for t in use:
                prev,last=frame_pair(t)
                if not (prev<=last<=t):
                    raise ValueError("Future frame")
                s0=source["values"][str(prev)]
                s1=source["values"][str(last)]
                point=dict(tag=tag,task=r["task"],split=r["split"],goal=goal,t=t,
                           motor=commands_at(r["commands"],t,r["limit"]),
                           now=feats[last],delta=feats[last]-feats[prev],prob=np.array([s1,s1-s0]))
                # Only training points are given labels in the regression code.
                if r["split"]=="train":
                    stop=r["holds"][str(t)]
                    go=r["holds"][str(t+40)]
                    point["target"]=[int(go["end"])-int(stop["end"]),-int(stop["end"]),-int(stop["pred_at_stop"])]
                points.append(point)
    return points


def kernel(block,mask):
    # Fit the mean and energy scale on source training prefixes only.
    x=np.asarray(block,dtype=float)
    z=x-x[mask].mean(0)
    z/=max(float(np.sqrt(np.mean(np.sum(z[mask]**2,axis=1)))),1e-8)
    return z@z[mask].T


def regress(k,mask,y):
    # Multi-output kernel ridge with unpenalized intercept; all hyperparameters fixed.
    base=y.mean(0)
    return base+k@np.linalg.solve(k[mask]+np.eye(mask.sum()),y-base)


def fit(points,omit):
    mask=np.array([p["split"]=="train" and p["task"]!=omit and p["goal"]=="goal" for p in points])
    target=np.array([p["target"] for p,ok in zip(points,mask) if ok],float)
    ks={k:kernel([p[k] for p in points],mask) for k in ("motor","now","delta","prob")}
    full=regress(sum(ks.values())/4,mask,target)
    scores=dict(advantage=full[:,0],after_hold=full[:,1],current=full[:,2],
                always_sign=full[:,0],motor=regress(ks["motor"],mask,target)[:,0],
                no_history=regress((ks["motor"]+ks["now"])/2,mask,target)[:,0])
    if not all(np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Nonfinite gate")
    predicted={}
    for i,p in enumerate(points):
        if p["split"]=="train" or (p["split"]=="calibration" and p["task"]==omit):
            continue
        if p["split"]=="fresh" and omit and p["task"]!=omit:
            continue
        predicted.setdefault(p["tag"],{})[p["goal"]]={k:float(v[i]) for k,v in scores.items()}
    return dict(omit=omit,source=sorted({p["tag"] for p,m in zip(points,mask) if m}),
                labels={str(i):int((target[:,0]==i).sum()) for i in (-1,0,1)},predicted=predicted)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--source-only",action="store_true")
    p.add_argument("--scripted",action="store_true")
    args=p.parse_args()
    rows=read_rows(args.runs,args.source_only,args.scripted)
    pts=extract(rows)
    print("Distinct scenes",len(rows),"readouts",len(pts),flush=True)
    folds={}
    for omit in (None,*TARGETS):
        f=fit(pts,omit)
        print(omit,len(f["source"]),f["labels"],flush=True)
        folds[omit or "all"]=f
    write_json(args.output,folds)


if __name__=="__main__":
    main()
