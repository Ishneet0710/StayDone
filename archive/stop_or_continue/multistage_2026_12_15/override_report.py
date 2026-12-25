"""Exploratory continuations at the release or 40% stop. See frozen_inputs/override.txt."""
import argparse
import json
from pathlib import Path
import numpy as np
from cases import HERE, TARGETS, CFG
from compare import calibrate
from readout import read_rows,folder,commands_at,regress
from roboeval_timing import write_json


def build(rows,loc,path):
    # Preserve exact inner products so numerical reproduction needs no RGB images or model weights.
    clips=[]
    for r in rows:
        with np.load(loc/"features"/(r["tag"]+".npz")) as f:
            t=r["rules"]["cap_4"]
            if not np.array_equal(f["idx"],[t-5,t]) or f["feat"].shape!=(2,51,768):
                raise ValueError(r["tag"])
            clips.append(f["feat"].astype(np.float64).reshape(2,-1))
    before,now=np.stack(clips,axis=1)
    diff=now-before
    np.savez_compressed(path,names=[r["tag"] for r in rows],now=now@now.T,delta=diff@diff.T)


def centered(gram,train):
    # Center and scale using training data only, then keep only training columns.
    pair=gram[:,train]
    z=pair-pair.mean(1,keepdims=True)-pair[train].mean(0)+pair[train].mean()
    return z/max(np.diag(z[train]).mean(),1e-12)


def load(rows,root,archive,compute=False):
    loc=folder(root,"override",(HERE/"override.id").read_text().strip())
    signals=[]
    for r in rows:
        data=json.loads((loc/"verified"/(r["tag"]+".json")).read_text())
        t=r["rules"]["cap_4"]
        s=max(r["rules"]["guarded"],r["limit"]*4//10)
        a,b=data["early"],data["late"]
        # The original stage probes are separate from the native predicate replay.
        ref={k:v for k,v in r["holds"][str(t)].items() if k not in ("stage_at","stage_held")}
        if (data["tag"]!=r["tag"] or a!=ref or b["planned_stop"]!=s or
            not b["prefix_exact"] or b["checkpoint_fingerprint"]!=a["checkpoint_fingerprint"]
            or a["initial_fingerprint"]!=b["initial_fingerprint"] or b["steps"]!=min(s,len(r["commands"]))
            or (b["forced_failure"] and b["end"])
            or (not b["forced_failure"] and (len(b["hold"])!=100 or b["end"]!=(b["hold"][-1]=="1")))):
            raise ValueError(r["tag"])
        r["pair"]=(a,b)
        signals.append(commands_at(r["commands"],t,r["limit"]))
    motor=np.stack(signals)
    if compute:
        build(rows,loc,archive)
    with np.load(archive) as f:
        if f["names"].tolist()!=[r["tag"] for r in rows]:
            raise ValueError("Feature mismatch")
        return [motor@motor.T,f["now"],f["delta"]]


def choose(rows,grams,task,omit):
    train=np.array([r["split"]=="train" and r["task"]!=omit for r in rows])
    valid=[i for i,r in enumerate(rows) if r["split"]=="calibration" and r["task"]!=omit]
    test=[i for i,r in enumerate(rows) if r["split"]=="fresh" and r["task"]==task]
    if train.sum()!=(112 if omit else 128) or len(valid)!=(42 if omit else 48) or len(test)!=16:
        raise ValueError("Unexpected split")
    ks=[centered(g,train) for g in grams]
    def targets(pair):
        a,b=[int(x["end"]) for x in pair]
        return [b-a,1-a]
    y=np.array([targets(r["pair"]) for i,r in enumerate(rows) if train[i]])
    signed,fail=regress(sum(ks)/len(ks),train,y).T
    motor=regress(ks[0],train,y)[:,0]
    preds=dict(advantage=signed,sign=signed,fail=fail,motor=motor)
    cuts={k:(0. if k=="sign" else calibrate([(v[i],*rows[i]["pair"]) for i in valid]))
          for k,v in preds.items()}
    same=[r["pair"] for r in rows if r["split"]=="train" and r["task"]==task]
    static=sum(int(b["end"])-int(a["end"]) for a,b in same)>0
    for i in test:
        r=rows[i]
        r["options"].update(stop=False,wait=True,task_rule=static)
        for k,v in preds.items():
            r["options"][("omitted_" if omit else "known_")+k]=bool(v[i]>cuts[k])
    return cuts


def summarize(rows,grams):
    for r in rows:
        r["options"]={}
    cuts={task:{mode:choose(rows,grams,task,omit) for mode,omit in [("omitted",task),("known",None)]}
          for task in TARGETS}
    records=[]
    for r in rows:
        if r["split"]=="fresh":
            records.append(dict(tag=r["tag"],task=r["task"],options=r["options"],
                                end=[b["end"] for b in r["pair"]],steps=[b["steps"] for b in r["pair"]]))
    groups={}
    for name,tasks in {**{k:[k] for k in TARGETS},"all":TARGETS,"primary":CFG["primary"]}.items():
        batch=[r for r in records if r["task"] in tasks]
        table={}
        for choice in batch[0]["options"]:
            a=[(r,r["options"][choice]) for r in batch]
            table[choice]=dict(success=sum(r["end"][x] for r,x in a),waits=sum(x for r,x in a),
                wins=sum(r["end"][x] and not r["end"][0] for r,x in a),
                losses=sum(not r["end"][x] and r["end"][0] for r,x in a),
                mean_steps=sum(r["steps"][x] for r,x in a)/len(batch))
        groups[name]=dict(n=len(batch),table=table,ceiling=sum(any(r["end"]) for r in batch))
    return dict(cuts=cuts,groups=groups,decisions=records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--kernels",type=Path,required=True)
    p.add_argument("--compute",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    rows=read_rows(args.runs)
    report=summarize(rows,load(rows,args.runs,args.kernels,args.compute))
    write_json(args.output,report)
    print("Ceilings",{k:v["ceiling"] for k,v in report["groups"].items()})
    for k,v in report["groups"]["all"]["table"].items():
        print(k,[report["groups"][t]["table"][k]["success"] for t in TARGETS],v)
