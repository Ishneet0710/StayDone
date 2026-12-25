"""Acquire exact-event observations at a strong baseline, and branch at the other event."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
from cases import HERE, TARGETS, episodes, trace, rules
from roboeval_timing import replay_branch,write_json

VIEWS=("head","left_wrist","right_wrist")


class Record:
    def __init__(self,env):
        self.env=env

    def __getattr__(self,key):
        return getattr(self.env,key)

    def reset(self,seed):
        from roboeval_solution.sim import speedups
        self.i=0
        self.frames=[]
        speedups.set_render(self.env,False)
        obs=self.env.reset(seed=seed)
        self.digest=hashlib.sha256(np.asarray(self.env._mojo.physics.data.qpos).tobytes()).hexdigest()
        return obs

    def step(self,a):
        from roboeval_solution.sim import speedups
        self.i+=1
        keep=self.i in self.capture
        speedups.set_render(self.env,keep)
        result=self.env.step(a)
        if keep:
            self.frames.append(np.stack([np.array(result[0]["rgb_"+v],np.uint8,copy=True) for v in VIEWS]))
        return result


def run(task,out):
    from roboeval_solution.sim import speedups
    speedups.install_shared_gl()
    speedups.install()
    speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface=submission.Interface.from_dict({"action_mode":{"absolute":False,"ee":True},"control_frequency":20,
        "observation":{"proprioception":True,"cameras":[{"name":v,"resolution":[256,256],"rgb":True,
                                                        "depth":False} for v in VIEWS]}})
    env=Record(submission.make_env(task,"PositionAndOrientation",iface))
    src=dict(line.split() for line in (HERE/"source.tsv").read_text().splitlines())
    src["fresh"]=dict(line.split() for line in (HERE/"next.tsv").read_text().splitlines())["branch"]
    for split in (["train","calibration","fresh"] if task in TARGETS else ["train","calibration"]):
        for ep in episodes(task,split):
            start,a,y=trace(task,split,ep)
            job=src["fresh" if split=="fresh" else str(ep["seed"]%2)]
            name=start.tag+".json"
            row=json.loads((Path("runs")/("sd860-branch-"+job)/name).read_text())
            t=row["rules"]["cap_4"]
            wait=max(row["rules"]["guarded"],row["limit"]*4//10)
            env.capture=(t-5,t)
            early=replay_branch(env,start,a,y,t,t)
            ref=row["holds"][str(t)]
            if (env.digest!=row["positions"] or not early["prefix_exact"] or early["forced_failure"]
                  or any(early[k]!=ref[k] for k in ("checkpoint_fingerprint","hold","end"))):
                raise ValueError("Initial replay "+start.tag)
            x=np.stack(env.frames)
            if x.shape!=(2,3,3,256,256):
                raise ValueError(x.shape)
            np.savez_compressed(out/"frames"/(start.tag+".npz"),t=env.capture,
                                **{v:x[:,i] for i,v in enumerate(VIEWS)})
            env.capture=()
            late=replay_branch(env,start,a,y,wait,t)
            if (env.digest!=row["positions"] or not late["prefix_exact"]
                or late["checkpoint_fingerprint"]!=early["checkpoint_fingerprint"]
                or late["steps"]!=min(wait,len(a)) or
                str(wait) in row["holds"] and row["holds"][str(wait)]["hold"]!=late["hold"]):
                raise ValueError("Later replay "+start.tag)
            write_json(out/"verified"/name,dict(tag=start.tag,early=early,late=late))
            print("Verified",start.tag,flush=True)


if __name__=="__main__":
    run(sys.argv[1],Path(sys.argv[2]))
