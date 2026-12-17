"""Run the scripted controller on every prefix. Verify every issued action as well as success."""
import sys
from pathlib import Path
import json
import numpy as np
from roboeval_solution.sim import scripted, speedups

from tray_check import Controlled
from replay_scripted import validate
from study import load_rows
from roboeval_timing import replay_branch, Start, write_json


class Live(Controlled):
    def __init__(self,env,stop,task):
        super().__init__(env,stop,False)
        self.policy=scripted.for_family(task)

    def reset(self,seed):
        self.ctl,_=scripted.make(self.policy,seed=seed*16,randomize=True,retry=False)
        self.i=0
        self.mismatches=[]
        speedups.set_render(self.env,False)
        return self.env.reset(seed=seed)


def run(task,shard,out):
    import replay_lib
    env=replay_lib.make_envs_factory()(task)
    for r in load_rows():
        if r["task"]!=task or r["split"]!="fresh" or r["seed"]%2!=shard:
            continue
        tag=r["tag"]
        m=json.loads((out/"meta"/(tag+".json")).read_text())
        with np.load(out/"trace"/(tag+".npz")) as f:
            a,y=f["actions"],f["truth"]
        pred=json.loads((out/"pred"/(tag+".json")).read_text())
        rules={**m["rules"],**pred["rules"]}
        start=Start(task,"development",m["seed"],tag,str(out),m["limit"],"",
                    "fail" if m["forced"] else "budget",m["initial"])
        holds={}
        for t in sorted(set(rules.values())):
            runner=Live(env,t,task)
            b=replay_branch(runner,start,a,y,t,t)
            if (not b["prefix_exact"] or runner.mismatches or not b["forced_failure"] and len(b["hold"])!=100):
                raise ValueError(f"Different prefix {tag} {t} {runner.mismatches[:5]}")
            b["scripted_actions_exact"]=True
            holds[str(t)]=b
        row={**m,"rules":rules,"holds":holds,"scores":pred["scores"],
             "commands":a[:,12:14].astype(int).tolist(),"predicates":"".join("1" if v else "0" for v in y)}
        validate(row)
        write_json(out/"results"/(tag+".json"),row)
        print("Verified",tag,len(holds),flush=True)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
