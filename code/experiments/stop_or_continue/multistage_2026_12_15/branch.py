"""Re-run each candidate from its reset, measuring the native goal and optional stage outcomes."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from cases import TARGETS,SOURCES,episodes,trace,rules,times
from roboeval_timing import replay_branch,write_json


def auxiliary(env,task):
    if task=="StackSingleBookShelf":
        book=env.books[0]
        # Separate diagnostic: apply the pickup task's goal to the shelving trajectory.
        return bool(book.body.get_position()[2]>=.77 and not book.is_colliding(env.book_shelf.counter)
                    and not book.is_colliding(env._floor)
                    and any(env.robot.is_gripper_holding_object(book,s) for s in env.robot.grippers))
    if task=="PackBox":
        return bool(np.any(np.abs(np.asarray(env.packing_box.get_state()))<env._TOLERANCE))
    return None


class Watch:
    def __init__(self,env,task):
        self.env=env
        self.task=task

    def __getattr__(self,name):
        return getattr(self.env,name)

    def reset(self,seed):
        self.extra=[]
        out=self.env.reset(seed=seed)
        # Independent object-inclusive check across branches even if the legacy digest lacks objects.
        m=self.env._mojo.physics.data
        self.reset_hash=hashlib.sha256(np.asarray(m.qpos).tobytes()).hexdigest()
        return out

    def step(self,a):
        result=self.env.step(a)
        self.extra.append(auxiliary(self.env,self.task))
        return result


def run(env,task,split,ep):
    s,a,y=trace(task,split,ep)
    cmds=a[:s.deadline,12:14].astype(int).tolist()
    r=rules(task,cmds)
    branches={}
    states=set()
    for t in times(r):
        b=replay_branch(env,s,a,y,t,t)
        states.add(env.reset_hash)
        if (not b["prefix_exact"] or b["steps"]!=min(len(a),t)
                or b["pred_at_stop"]!=bool(y[b["steps"]-1])
                or not b["forced_failure"] and (not b["checkpoint_fingerprint"] or len(b["hold"])!=100)):
            raise ValueError(f"Mismatch {s.tag} {t}")
        if task in TARGETS and env.extra[-1] is not None:
            b.update(stage_at=env.extra[b["steps"]-1],stage_held=bool(not b["forced_failure"] and env.extra[-1]))
        branches[str(t)]=b
    if len(states)!=1:
        raise ValueError(f"Reset differs {s.tag}")
    return dict(task=task,split=split,tag=s.tag,seed=s.seed,limit=s.deadline,initial=s.initial_fingerprint,
                positions=states.pop(),rules=r,commands=cmds,termination=s.termination,
                predicates="".join("1" if v else "0" for v in y[:s.deadline]),holds=branches,
                action_digest=hashlib.sha256(a.tobytes()).hexdigest())


if __name__=="__main__":
    import replay_lib
    p=argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("group",choices=("source","fresh"))
    p.add_argument("shard",type=int)
    p.add_argument("shards",type=int)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    env=Watch(replay_lib.make_envs_factory()(args.task),args.task)
    for split in (("train","calibration") if args.group=="source" else ("fresh",)):
        for ep in episodes(args.task,split)[args.shard::args.shards]:
            row=run(env,args.task,split,ep)
            write_json(args.out/(row["tag"]+".json"),row)
            print("Checked",row["tag"],len(row["holds"]),flush=True)
