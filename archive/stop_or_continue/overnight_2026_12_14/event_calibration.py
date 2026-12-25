"""Exploratory, recalibrate known-task keep decisions on 24 archived calibration scenes."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

from holds import HERE, TARGETS, location, plan
from study import load_rows
from roboeval_timing import step_result, legacy_initial_fingerprint, write_json
from settle import VIEWS, TIMES


def cal_rows():
    return [r for r in load_rows() if r["split"]=="calibration" and r["task"] in TARGETS]


def render(task,out):
    from roboeval_solution.sim import speedups
    speedups.install_shared_gl()
    speedups.install()
    speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface=submission.Interface.from_dict({"action_mode":{"absolute":False,"ee":True},"control_frequency":20,
        "observation":{"proprioception":True,"cameras":[{"name":key,"resolution":[256,256],"rgb":True,
                                                       "depth":False} for key in VIEWS]}})
    env=submission.make_env(task,"PositionAndOrientation",iface)
    limit,timer,rule=TARGETS[task]
    for r in cal_rows():
        if r["task"]!=task:
            continue
        tag=r["tag"]
        with np.load(location(task,"calibration")/"trace"/(tag+".npz")) as f:
            a,y=f["actions"],f["succ"]
        if hashlib.sha256(a.tobytes()).hexdigest()!=r["trace_digest"]:
            raise ValueError(tag)
        t=plan(r["commands"],limit,timer)[rule]
        speedups.set_render(env,False)
        obs,_=env.reset(seed=r["seed"])
        if legacy_initial_fingerprint(obs,env,task)!=r["initial"]:
            raise ValueError(tag)
        for i,action in enumerate(a[:t],1):
            speedups.set_render(env,i==t)
            obs,success,failed=step_result(env,action)
            if failed or success!=y[i-1]:
                raise ValueError(f"prefix {tag} {i}")
        camera=[]
        hold=np.zeros_like(a[t-1])
        hold[12:14]=a[t-1,12:14]
        flags=""
        dead=False
        for i in range(101):
            if i:
                speedups.set_render(env,i in TIMES)
                obs,success,failed=step_result(env,hold)
                dead |= failed
                flags+="1" if success and not dead else "0"
            if i in TIMES:
                camera.append(np.stack([np.asarray(obs["rgb_"+v],np.uint8).copy() for v in VIEWS]))
        if str(t) in r["holds"] and flags!=r["holds"][str(t)]["hold"]:
            raise ValueError(f"hold {tag}")
        np.savez_compressed(out/"frames"/(tag+".npz"),t=np.asarray(TIMES),
                            **{k:np.stack(camera)[:,j] for j,k in enumerate(VIEWS)})
        write_json(out/"verified"/(tag+".json"),dict(tag=tag,step=t,hold=flags,end=flags[-1]=="1"))
        print("Verified",tag,t,flush=True)


def infer(out):
    import torch
    from learn import Net, SEEDS
    from holds import SOURCES
    folder=Path("runs")/("sd850-learn-"+(HERE/"learn.id").read_text().strip())
    rows=cal_rows()
    batch={}
    for r in rows:
        tag=r["tag"]
        batch[tag]=json.loads((out/"verified"/(tag+".json")).read_text())
    with torch.inference_mode():
        samples=[]
        for tag in batch:
            with np.load(out/"features"/(tag+".npz")) as f:
                np.testing.assert_array_equal(f["idx"], TIMES)
                samples.append(f["feat"])
        x=torch.from_numpy(np.concatenate(samples)).cuda()
        ids=torch.tensor([list(SOURCES).index(r["task"]) for r in rows],device="cuda").repeat_interleave(4)
        for key in ("indexed_now","indexed_held"):
            values=[]
            for seed in SEEDS:
                obj=torch.load(folder/f"all_{key}_{seed}.pt",map_location="cpu",weights_only=True)
                net=Net("indexed",0)
                net.load_state_dict(obj["model"])
                net.cuda().eval()
                values.append(net(x,ids,None).cpu().numpy())
            for tag,scores in zip(batch,np.mean(values,axis=0,dtype=np.float64).reshape(-1,4),strict=True):
                batch[tag][key]=scores.tolist()
    write_json(out/"calibration.json",batch)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["infer",*TARGETS])
    p.add_argument("out",type=Path)
    a=p.parse_args()
    if a.mode=="infer":
        infer(a.out)
    else:
        render(a.mode,a.out)
