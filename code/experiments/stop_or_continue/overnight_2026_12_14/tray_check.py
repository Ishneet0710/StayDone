"""Diagnose the mismatching LiftTray prefix with original camera configuration."""
from pathlib import Path
import sys
import json
import numpy as np
from roboeval_solution.sim import scripted, speedups
from scripted import VIEWS
from roboeval_timing import step_result, write_json, replay_branch, Start
from replay_scripted import validate


def make():
    speedups.install_shared_gl()
    speedups.install()
    speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface=submission.Interface.from_dict({"action_mode":{"absolute":False,"ee":True},"control_frequency":20,
        "observation":{"proprioception":True,
        "cameras":[{"name":v,"resolution":[256,256],"rgb":True,"depth":False} for v in VIEWS]}})
    return submission.make_env("LiftTray","PositionAndOrientation",iface)


class Controlled:
    def __init__(self, env, stop, render):
        self.env=env
        self.stop=stop
        self.render=render

    def __getattr__(self,k):
        return getattr(self.env,k)

    def reset(self,seed):
        self.ctl,_=scripted.make("lifttray",seed=seed*16,randomize=True,retry=False)
        self.i=0
        self.mismatches=[]
        speedups.set_render(self.env,False)
        return self.env.reset(seed=seed)

    def step(self,action):
        tick=self.i
        self.i+=1
        speedups.set_render(self.env,self.render and tick<self.stop and self.i%10==0)
        if tick>=self.stop:
            return self.env.step(action)
        act=np.array(self.ctl(self.env,tick),dtype=np.float32,copy=True)
        act[12:14]=(act[12:14]>.5).astype(np.float32)
        o=self.env.step(act)
        if not np.array_equal(act,action):
            self.mismatches.append(self.i)
        return o


def main(src,out):
    tag="LiftTray_8500014_r0"
    m=json.loads((src/"meta"/(tag+".json")).read_text())
    with np.load(src/"trace"/(tag+".npz")) as f:
        a,y=f["actions"],f["truth"]
    pred=json.loads((src/"pred"/(tag+".json")).read_text())
    rules={**m["rules"],**pred["rules"]}
    start=Start(m["task"],"development",m["seed"],tag,str(src),m["limit"],"","budget",m["initial"])
    env=make()
    diagnostics={}
    for mode in ["recorded","live","live_rendered"]:
        speedups.set_render(env,False)
        runner=env if mode=="recorded" else Controlled(env,len(a),mode=="live_rendered")
        runner.reset(seed=m["seed"])
        yy=np.array([step_result(runner,c.copy())[1] for c in a])
        diffs=(np.flatnonzero(yy!=y)+1).tolist()
        changes=runner.mismatches if mode!="recorded" else []
        diagnostics[mode]=dict(mismatched_truth=diffs,mismatched_actions=changes)
        print(mode,len(diffs),diffs[:12],len(changes),changes[:12],flush=True)
    write_json(out/"diagnostic.json",diagnostics)
    holds={}
    for t in sorted(set(rules.values())):
        runner=Controlled(env,t,True)
        b=replay_branch(runner,start,a,y,t,t)
        if not b["prefix_exact"] or runner.mismatches or not b["hold"] or len(b["hold"])!=100:
            raise ValueError(f"Could not reproduce prefix {tag} {t} {runner.mismatches[:4]}")
        holds[str(t)]=b
    row={**m,"rules":rules,"holds":holds,"scores":pred["scores"],
        "commands":a[:,12:14].astype(int).tolist(),"predicates":"".join("1" if v else "0" for v in y)}
    validate(row)
    print("Matched all",len(holds),"prefixes and actions",flush=True)
    write_json(out/(tag+".json"),row)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
