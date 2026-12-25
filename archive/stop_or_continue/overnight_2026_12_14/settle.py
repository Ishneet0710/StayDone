"""Exploratory. Replay the locked physical stop and acquire real simulated hold observations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from holds import HERE, TARGETS, location
from study import load_rows
from roboeval_timing import (step_result, legacy_initial_fingerprint, checkpoint_fingerprint,
                             write_json)

VIEWS = ("head","left_wrist","right_wrist")
TIMES = (0,5,20,100)


def replay(task, out):
    from roboeval_solution.sim import speedups
    speedups.install_shared_gl()
    speedups.install()
    speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface = submission.Interface.from_dict({"action_mode":{"absolute":False,"ee":True},
        "control_frequency":20, "observation":{"proprioception":True,
        "cameras":[{"name":key,"resolution":[256,256],"rgb":True,"depth":False} for key in VIEWS]}})
    env = submission.make_env(task,"PositionAndOrientation",iface)
    path = location(task,"fresh")
    for r in load_rows():
        if r["split"]!="fresh" or r["task"]!=task:
            continue
        t,tag = r["rules"]["fixed"],r["tag"]
        prior = r["holds"][str(t)]
        with np.load(path/"trace"/(tag+".npz")) as f:
            actions,truth = f["actions"],f["succ"]
        if prior["forced_failure"] or hashlib.sha256(actions.tobytes()).hexdigest()!=r["trace_digest"]:
            raise ValueError(tag)
        speedups.set_render(env,False)
        obs,_ = env.reset(seed=r["seed"])
        if legacy_initial_fingerprint(obs,env,task)!=r["initial"]:
            raise ValueError("reset "+tag)
        camera = []
        def capture(o):
            return np.stack([np.asarray(o["rgb_"+v],np.uint8).copy() for v in VIEWS])
        previous = (t//10)*10
        for i,action in enumerate(actions[:t],1):
            speedups.set_render(env,i in (previous,t))
            obs,ok,failed = step_result(env,action)
            if failed or ok!=truth[i-1]:
                raise ValueError(f"prefix {tag} {i}")
            if i==previous:
                before = capture(obs)
            if i==t:
                camera.append(capture(obs))
        if checkpoint_fingerprint(obs,env,task,actions[t-1])!=prior["checkpoint_fingerprint"]:
            raise ValueError("checkpoint "+tag)
        with np.load(path/"frames"/(tag+".npz")) as f:
            ix,=np.flatnonzero(f["t"]==previous)
            original = np.stack([f[k][ix] for k in VIEWS])
            px = np.abs(original.astype(float)-before)
        hold = np.zeros_like(actions[0])
        hold[12:14] = actions[t-1,12:14]
        flags,dead = "",False
        for h in range(1,101):
            speedups.set_render(env,h in TIMES)
            obs,ok,failed = step_result(env,hold)
            dead |= failed
            flags += "1" if ok and not dead else "0"
            if h in TIMES:
                camera.append(capture(obs))
        if flags!=prior["hold"] or len(camera)!=4:
            raise ValueError(f"hold {tag}")
        images=np.stack(camera)
        np.savez_compressed(out/"frames"/(tag+".npz"),t=np.asarray(TIMES),
                            **{key:images[:,i] for i,key in enumerate(VIEWS)})
        write_json(out/"verified"/(tag+".json"),dict(tag=tag,step=t,frame=previous,hold=flags,
                  rgb_mae=float(px.mean()),max_error=float(px.max()),end=prior["end"],forced_in_hold=dead))
        print("Verified",tag,"RGB mean absolute difference",px.mean(),flush=True)


def infer(out):
    import torch
    from learn import Net, SEEDS
    rows = [r for r in load_rows() if r["split"]=="fresh"]
    path = Path("runs")/("sd850-learn-"+(HERE/"learn.id").read_text().strip())
    thresholds = json.loads((HERE/"thresholds.json").read_text())
    scores = {}
    from holds import SOURCES
    for task in TARGETS:
        tags = [r["tag"] for r in rows if r["task"]==task]
        feats = []
        for tag in tags:
            with np.load(out/"features"/(tag+".npz")) as f:
                np.testing.assert_array_equal(f["idx"],TIMES)
                feats.append(f["feat"])
            scores[tag]=json.loads((out/"verified"/(tag+".json")).read_text())
        x=torch.from_numpy(np.concatenate(feats)).cuda()
        with torch.inference_mode():
            for fold in ["all",task]:
                heads = ["shared_now","shared_held"]
                if fold=="all":
                    heads += ["indexed_now","indexed_held"]
                for head in heads:
                    variant=head.split("_")[0]
                    ids = torch.full((len(x),),list(SOURCES).index(task) if variant=="indexed" else 0,device="cuda")
                    logits=[]
                    for seed in SEEDS:
                        w=torch.load(path/f"{fold}_{head}_{seed}.pt",map_location="cpu",weights_only=True)
                        net=Net(variant,0)
                        net.load_state_dict(w["model"])
                        net.cuda().eval()
                        logits.append(net(x,ids,None).cpu().numpy())
                    values=np.mean(logits,axis=0,dtype=np.float64).reshape(len(tags),len(TIMES))
                    for tag,v in zip(tags,values,strict=True):
                        key=("seen_" if fold=="all" else "heldout_")+head
                        scores[tag][key]=dict(scores=v.tolist(),keeps=(v>=thresholds[fold][head]["accept"]).tolist())
    write_json(out/"settle.json",dict(times=TIMES,records=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["infer",*TARGETS])
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if args.mode=="infer":
        infer(args.out)
    else:
        replay(args.mode,args.out)
