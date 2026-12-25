"""Frozen goal-conditioned features. Never feed the frame after a decision to the judge."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from cases import (TARGETS,SOURCES,episodes,trace,rules,path_for,PROMPTS,decision_steps)
from roboeval_timing import write_json


def clip(frames,ticks,t):
    j=np.searchsorted(ticks,t,side="right")
    if not j or ticks[j-1]!=t:
        raise ValueError(t)
    indices=np.rint(np.linspace(0,j-1,8)).astype(int)
    return np.ascontiguousarray(frames[indices].transpose(0,2,3,1))


def frame_pair(t):
    last=10*(t//10)
    return max(10,last-30),last


def main(model,group,out,checkpoint):
    if model=="rbm":
        from score import Scorer
        judge=Scorer(checkpoint)
        def score(x,goal,tag):
            return judge(x,goal,tag)
    else:
        from models import TopReward
        from PIL import Image
        judge=TopReward(checkpoint)
        def score(x,goal,tag):
            return float(judge.yn([Image.fromarray(z) for z in x],goal)),None
    splits={"source":["calibration","train"],"fresh":["fresh"],
            "top":["calibration","fresh"]}[group]
    for split in splits:
        for task in (TARGETS if split=="fresh" else SOURCES):
            folder=path_for(task,split)
            for ep in episodes(task,split):
                s,a,_=trace(task,split,ep)
                opts=rules(task,a[:s.deadline,12:14].astype(int).tolist())
                steps=decision_steps(opts) if (split=="train" and model=="rbm") else [opts["first_guard_or_120"]]
                checks=sorted({q for t in steps if t<=len(a) and t>=10 for q in frame_pair(t)})
                with np.load(folder/"frames"/(s.tag+".npz")) as f:
                    frames,ticks=f["head"],f["t"]
                if not np.array_equal(ticks[ticks<=s.deadline],np.arange(10,min(s.deadline,len(a))+1,10)):
                    raise ValueError(s.tag)
                prompts={"goal":PROMPTS[task]}
                if task=="StackSingleBookShelf":
                    prompts["pickup"]=PROMPTS["PickSingleBookFromTable"]
                if task=="PackBox":
                    prompts["one_flap"]="Close at least one flap of the box."
                values={}
                for name,goal in prompts.items():
                    logits,features=[],[]
                    for t in checks:
                        value,phi=score(clip(frames,ticks,t),goal,f"{s.tag}:{t}:{name}")
                        logits.append(float(value))
                        if phi is not None:
                            features.append(phi)
                    if model=="rbm" and features:
                        np.savez(out/(s.tag+"-"+name+".npz"),idx=checks,feat=np.asarray(features,np.float32))
                    values[name]=dict(prompt=goal,values=dict(zip(map(str,checks),logits)))
                write_json(out/(s.tag+".json"),dict(model=model,tag=s.tag,split=split,
                           start_frame=hashlib.sha256(frames[0].tobytes()).hexdigest(),
                           action_digest=hashlib.sha256(a.tobytes()).hexdigest(),scores=values))
                print(s.tag,len(checks),flush=True)


if __name__=="__main__":
    main(sys.argv[1],sys.argv[2],Path(sys.argv[3]),sys.argv[4])
