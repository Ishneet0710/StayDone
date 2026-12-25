"""Replay the cached command streams without producing unused camera images."""
from pathlib import Path
import sys
import json
import numpy as np

from scripted import replay
from holds import TARGETS, plan, grid
from study import load_rows
from roboeval_timing import write_json


def validate(row):
    task=row["task"]
    limit,timer,fixed=TARGETS[task]
    commands,truth=row["commands"],row["predicates"]
    q=plan(commands,limit,timer)
    q["fixed"]=q[fixed]
    if (row["steps"]!=len(commands) or len(commands)!=len(truth)
            or (row["first"]!=(truth.index("1")+1 if "1" in truth else None))
            or row["timeline"]!=grid(limit,q["guarded"])
            or any(row["rules"][k]!=q[k] for k in ("deadline","timer","fixed","guarded"))):
        raise ValueError("Trace and recorded stopping times differ")


def run(task,shard,out):
    import replay_lib
    env=replay_lib.make_envs_factory()(task)
    for r in load_rows():
        if r["task"]!=task or r["split"]!="fresh" or r["seed"]%2!=shard:
            continue
        tag=r["tag"]
        replay(r,env,out)
        result=out/"results"/(tag+".json")
        row=json.loads(result.read_text())
        with np.load(out/"trace"/(tag+".npz")) as f:
            row["commands"]=f["actions"][:,12:14].astype(int).tolist()
            row["predicates"]="".join("1" if v else "0" for v in f["truth"])
        validate(row)
        write_json(result,row)
        print("Verified",tag,flush=True)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
