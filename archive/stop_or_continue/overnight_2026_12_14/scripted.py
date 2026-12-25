"""Secondary transfer stress test. Match the winner's 64 resets with the upstream scripted controllers."""
import argparse
import json
from pathlib import Path
import numpy as np
from holds import grid, HERE, TARGETS, plan
from study import load_rows
from roboeval_timing import (legacy_initial_fingerprint, replay_branch, step_result, Start, write_json)

VIEWS = ("head","left_wrist","right_wrist")
HEADS = ("shared_now","shared_held","indexed_now","indexed_held")


def collect(row, env, out):
    from roboeval_solution.sim import scripted, speedups
    task,seed,tag = row["task"],row["seed"],row["tag"]
    limit,timer,fixed = TARGETS[task]
    name=scripted.for_family(task)
    ctl,_=scripted.make(name,seed=seed*16,randomize=True,retry=False)
    speedups.set_render(env,False)
    obs,_=env.reset(seed=seed)
    initial=legacy_initial_fingerprint(obs,env,task)
    if initial!=row["initial"]:
        raise ValueError(f"Different reset {tag}")
    actions,truth,frames=[],[],[]
    for i in range(limit):
        act=np.array(ctl(env,i),dtype=np.float32,copy=True)
        if act.shape!=(14,) or not np.isfinite(act).all():
            raise ValueError(f"Action {tag} {i}")
        act[12:14]=(act[12:14]>.5).astype(np.float32)
        speedups.set_render(env,(i+1)%10==0)
        obs,ok,forced=step_result(env,act)
        truth.append(ok)
        actions.append(act.copy())
        if (i+1)%10==0:
            frames.append(np.stack([np.asarray(obs["rgb_"+k],np.uint8).copy() for k in VIEWS]))
        if forced:
            break
    actions=np.stack(actions)
    truth=np.asarray(truth)
    cmds=actions[:,12:14].astype(int).tolist()
    rules=plan(cmds,limit,timer)
    rules["fixed"]=rules[fixed]
    if not frames:
        if not forced:
            raise ValueError(tag)
    else:
        frames=np.stack(frames)
        np.savez_compressed(out/"frames"/(tag+".npz"),t=np.arange(1,len(frames)+1)*10,
                            **{k:frames[:,j] for j,k in enumerate(VIEWS)})
    np.savez_compressed(out/"trace"/(tag+".npz"),actions=actions,truth=truth)
    write_json(out/"meta"/(tag+".json"),dict(task=task,seed=seed,tag=tag,policy=name,initial=initial,
        forced=forced,limit=limit,steps=len(truth),first=int(truth.argmax()+1) if truth.any() else None,
        timeline=grid(limit,rules["guarded"]),rules={k:rules[k] for k in ("deadline","timer","fixed","guarded")}))


def replay(row,env,out):
    tag=row["tag"]
    m=json.loads((out/"meta"/(tag+".json")).read_text())
    with np.load(out/"trace"/(tag+".npz")) as f:
        a,y=f["actions"],f["truth"]
    pred=json.loads((out/"pred"/(tag+".json")).read_text())
    start=Start(row["task"],"development",row["seed"],tag,str(out),m["limit"],"",
                "fail" if m["forced"] else "budget",m["initial"])
    rules={**m["rules"],**pred["rules"]}
    holds={}
    for t in sorted(set(rules.values())):
        b=replay_branch(env,start,a,y,t,t)
        if (not b["prefix_exact"] or b["initial_fingerprint"]!=m["initial"] or
                b["steps"]!=min(t,len(a)) or (not b["forced_failure"] and len(b["hold"])!=100)):
            raise ValueError(f"Prefix mismatch {tag} {t}")
        holds[str(t)]=b
    write_json(out/"results"/(tag+".json"),{**m,"rules":rules,"holds":holds,"scores":pred["scores"]})


def sim(task,shard,phase,out):
    from roboeval_solution.sim import speedups
    speedups.install_shared_gl()
    speedups.install()
    speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface=submission.Interface.from_dict({"action_mode":{"absolute":False,"ee":True},"control_frequency":20,
        "observation":{"proprioception":True,
        "cameras":[{"name":key,"resolution":[256,256],"rgb":True,"depth":False} for key in VIEWS]}})
    env=submission.make_env(task,"PositionAndOrientation",iface)
    for r in load_rows():
        if r["task"]!=task or r["split"]!="fresh" or r["seed"]%2!=shard:
            continue
        (collect if phase=="collect" else replay)(r,env,out)
        print(phase,r["tag"],flush=True)


def infer(out):
    import torch
    from learn import SEEDS, Net
    from holds import SOURCES
    rows=[r for r in load_rows() if r["split"]=="fresh"]
    folder=Path("runs")/("sd850-learn-"+(HERE/"learn.id").read_text().strip())
    config=json.loads((HERE/"thresholds.json").read_text())["all"]
    table, tokens, tasks, refs = {}, [], [], []
    for r in rows:
        tag=r["tag"]
        m=json.loads((out/"meta"/(tag+".json")).read_text())
        table[tag]=dict(rules={k:m["limit"] for k in HEADS},scores={k:{} for k in HEADS})
        if m["steps"]<10:
            continue
        with np.load(out/"features"/(tag+".npz")) as f:
            ticks,values=f["idx"],f["feat"]
        for t in m["timeline"]:
            if t>m["steps"] or (t==m["steps"] and m["forced"]):
                continue
            i,=np.flatnonzero(ticks==t)
            tokens.append(values[i])
            tasks.append(list(SOURCES).index(r["task"]))
            refs.append((tag,t))
    x=torch.from_numpy(np.stack(tokens)).cuda()
    with torch.inference_mode():
        for key in HEADS:
            variant=key.split("_")[0]
            ix=torch.tensor(tasks,device="cuda")
            if variant=="shared":
                ix=torch.zeros_like(ix)
            values=[]
            for seed in SEEDS:
                obj=torch.load(folder/f"all_{key}_{seed}.pt",map_location="cpu",weights_only=True)
                model=Net(variant,0)
                model.load_state_dict(obj["model"])
                model.cuda().eval()
                values.append(model(x,ix,None).cpu().numpy())
            for (tag,t),s in zip(refs,np.mean(values,axis=0,dtype=np.float64),strict=True):
                table[tag]["scores"][key][str(t)]=float(s)
                if s>=config[key]["stop"]:
                    table[tag]["rules"][key]=min(t,table[tag]["rules"][key])
    for tag,r in table.items():
        write_json(out/"pred"/(tag+".json"),r)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("collect","infer","replay"))
    p.add_argument("out",type=Path)
    p.add_argument("--task",choices=TARGETS)
    p.add_argument("--shard",type=int)
    a=p.parse_args()
    if a.phase=="infer":
        infer(a.out)
    else:
        sim(a.task,a.shard,a.phase,a.out)
