"""Frozen transfer screen. Replay each stop from seed, re-executing the privileged controller."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from cases import CFG,SOURCES,PROMPTS,TARGETS,times,rules
from branch import Watch
from roboeval_timing import Start,step_result,legacy_initial_fingerprint,replay_branch,write_json


def controller(task,seed):
    from roboeval_solution.sim import scripted
    return scripted.make(scripted.for_family(task),seed=seed*16,randomize=True,retry=False)[0]


def action(ctl,env,i):
    a=np.array(ctl(env,i),dtype=np.float32,copy=True)
    if a.shape!=(14,) or not np.isfinite(a).all():
        raise ValueError("Bad action")
    a[12:14]=(a[12:14]>.5).astype(np.float32)
    return a


class Live(Watch):
    def reset(self,seed):
        from roboeval_solution.sim import speedups
        speedups.set_render(self.env,False)
        self.i=0
        self.ctl=controller(self.task,seed)
        return super().reset(seed)

    def step(self,a):
        if self.i<self.stop:
            cmd=action(self.ctl,self.env,self.i)
            obs=super().step(cmd)
            if not np.array_equal(a,cmd):
                raise ValueError(f"Different action {self.task} {self.i}")
            self.i+=1
            return obs
        return super().step(a)


def episode(task,seed,env,out):
    from roboeval_solution.sim import speedups
    tag=f"{task}_{seed}_r0"
    ctl=controller(task,seed)
    speedups.set_render(env,False)
    obs,_=env.reset(seed=seed)
    initial=legacy_initial_fingerprint(obs,env,task)
    positions=hashlib.sha256(np.asarray(env._mojo.physics.data.qpos).tobytes()).hexdigest()
    acts,truth,frames=[],[],[]
    limit=SOURCES[task][1]
    for i in range(limit):
        a=action(ctl,env,i)
        render=i<120 and (i+1)%10==0
        speedups.set_render(env,render)
        obs,ok,forced=step_result(env,a)
        if render:
            frames.append(np.asarray(obs["rgb_head"],np.uint8).copy())
        acts.append(a.copy())
        truth.append(ok)
        if forced:
            break
    a=np.stack(acts)
    y=np.asarray(truth)
    cmds=a[:,12:14].astype(int).tolist()
    opts=rules(task,cmds)
    start=Start(task,"fresh",seed,tag,str(out),limit,PROMPTS[task],"fail" if forced else "budget",initial)
    live=Live(env,task)
    holds={}
    for t in times(opts):
        live.stop=t
        b=replay_branch(live,start,a,y,t,t)
        if (not b["prefix_exact"] or b["steps"]!=min(t,len(a)) or positions!=live.reset_hash
            or not b["forced_failure"] and len(b["hold"])!=100):
            raise ValueError(f"Branch mismatch {tag} {t}")
        if live.extra[-1] is not None:
            b.update(stage_at=live.extra[b["steps"]-1],stage_held=bool(not b["forced_failure"] and live.extra[-1]))
        holds[str(t)]=b
    images=np.stack(frames)
    if images.shape[1:]!=(3,256,256):
        raise ValueError(images.shape)
    np.savez_compressed(out/"frames"/(tag+".npz"),head=images,t=np.arange(1,len(images)+1)*10)
    write_json(out/"branches"/(tag+".json"),dict(task=task,tag=tag,split="fresh",seed=seed,initial=initial,
           positions=positions,commands=cmds,rules=opts,holds=holds,limit=limit,termination=start.termination,
           action_digest=hashlib.sha256(a.tobytes()).hexdigest(),
           predicates="".join("1" if x else "0" for x in y)))
    print("Checked",tag,flush=True)


def run(task,shard,out):
    from roboeval_solution.sim import speedups
    speedups.install_shared_gl()
    speedups.install()
    speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface=submission.Interface.from_dict({"action_mode":{"absolute":False,"ee":True},"control_frequency":20,
        "observation":{"proprioception":True,"cameras":[{"name":"head","resolution":[256,256],"rgb":True,"depth":False}]}})
    env=submission.make_env(task,"PositionAndOrientation",iface)
    for i in range(shard,CFG["n"],2):
        episode(task,CFG["seed"]+i,env,out)


def infer(out,model):
    import json
    from score import Scorer
    from visual import frame_pair,clip
    judge=Scorer(str(model))
    files=sorted((out/"branches").glob("*.json"))
    if len(files)!=64:
        raise ValueError("Missing scripted episodes")
    for file in files:
        r=json.loads(file.read_text())
        tag=r["tag"]
        task=r["task"]
        t=r["rules"]["first_guard_or_120"]
        checks=sorted(set(frame_pair(t))) if len(r["commands"])>=t and t>=10 else []
        with np.load(out/"frames"/(tag+".npz")) as f:
            x,ticks=f["head"],f["t"]
        if x.shape[1:]==(256,3,256):
            # Invert the extra transpose in job 103162.
            x=x.transpose(0,2,3,1).copy()
        if x.shape[1:]!=(3,256,256):
            raise ValueError(x.shape)
        prompts={"goal":PROMPTS[task]}
        if task=="StackSingleBookShelf":
            prompts["pickup"]=PROMPTS["PickSingleBookFromTable"]
        if task=="PackBox":
            prompts["one_flap"]="Close at least one flap of the box."
        scores={}
        for name,prompt in prompts.items():
            rec={}
            vectors=[]
            for tick in checks:
                value,feat=judge(clip(x,ticks,tick),prompt,f"{tag}:{tick}:{name}")
                rec[str(tick)]=float(value)
                vectors.append(feat)
            if checks:
                np.savez(out/"visual"/(tag+"-"+name+".npz"),idx=checks,feat=np.asarray(vectors,np.float32))
            scores[name]=dict(prompt=prompt,values=rec)
        write_json(out/"visual"/(tag+".json"),dict(tag=tag,model="rbm",split="fresh",scores=scores,
               start_frame=hashlib.sha256(x[0].tobytes()).hexdigest(),action_digest=r["action_digest"]))
        print(tag,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="score":
        infer(Path(sys.argv[2]),sys.argv[3])
    else:
        run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
