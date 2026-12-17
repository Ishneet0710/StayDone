"""Fresh starts and selected source prefixes only. No historical evaluation folders."""
import json
from pathlib import Path
import numpy as np
from roboeval_release import events, protocol
from roboeval_guard import SOURCES, plan
from roboeval_timing import read_jsonl, Start, FORCED_TERMINATIONS
from roboeval_replication import verify_trace

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"protocol.json").read_text())
TARGETS = CFG["tasks"]
SPLITS = {"train":(8000000,16),"calibration":(9000000,6),"fresh":(CFG["seed"],CFG["n"])}
PROMPTS = {
    "PackBox":"Close both flaps of the box.",
    "StackSingleBookShelf":"Place the book on the shelf and release it.",
    "PickSingleBookFromTable":"Pick up the book from the table and keep holding it.",
    "StackTwoBlocks":"Stack one block on top of the other.",
    "LiftTray":"Lift the tray using both grippers.",
    "LiftPot":"Lift the pot with both grippers.",
    "CubeHandover":"Pass a cube from one arm to the other.",
    "RotateValve":"Rotate the valve.",
}
FRACTIONS = (2,3,4,5,6,8,10)


def path_for(task,split):
    if split in ("train","calibration"):
        return Path("runs")/f"roboeval-collection-{SOURCES[task][0]}.pbs201"/split
    if split!="fresh" or task not in TARGETS:
        raise ValueError(split)
    jobs=dict(line.split() for line in (HERE/"collection.tsv").read_text().splitlines())
    p=Path("runs")/("roboeval-pending-plan-study860-"+jobs[task])
    manifest=json.loads((p/"manifest.json").read_text())
    check=dict(family=task,split="development",protocol="study860",repeats=1,policy_max_batch=1,
               collection_horizon_multiplier=1,scenes=list(range(CFG["seed"],CFG["seed"]+CFG["n"])),
               roboeval_solution_git="05b530d8c6e9686002136f94241d428d90ef78ca",
               roboeval_policy_checkpoint="2bc39d46f595713c9e2f97007b4267473c01ca14")
    if any(manifest[k]!=v for k,v in check.items()) or (p/"protocol.json").read_bytes()!=(HERE/"protocol.json").read_bytes():
        raise ValueError(f"Manifest mismatch {task}")
    return p


def episodes(task,split):
    path=path_for(task,split)
    first,n=SPLITS[split]
    batch=sorted((ep for ep in read_jsonl(path/"episodes.jsonl") if ep["repeat"]==0),key=lambda r:r["seed"])
    if [r["seed"] for r in batch]!=list(range(first,first+n)):
        raise ValueError(f"Missing or repeated episodes {task} {split}")
    return batch


def trace(task,split,ep):
    path=path_for(task,split)
    c=ep["cont"]
    tag=f"{task}_{ep['seed']}_r0"
    _,limit,timer=SOURCES[task]
    if ep["family"]!=task or c["norm_steps"]!=limit or tag!=c["tag"]:
        raise ValueError(tag)
    start=Start(task,split,ep["seed"],tag,str(path),limit,PROMPTS[task],ep["termination"],c["init_hash"])
    with np.load(path/"trace"/(tag+".npz")) as f:
        a,y=f["actions"],f["succ"]
    if (not len(a) or len(a)!=len(y) or not np.isin(a[:,12:14],(0,1)).all()
        or len(a)<limit and start.termination not in FORCED_TERMINATIONS):
        raise ValueError(tag)
    if split=="fresh":
        with np.load(path/"plans"/(tag+".npz")) as f:
            verify_trace(start,a,f["t"],f["K"],f["pending_actions"])
    return start,a,y


def rules(task,commands):
    _,limit,timer=SOURCES[task]
    original=plan(commands,limit,timer)
    openings=list(events(commands[:limit],protocol()))
    guarded=sorted({e["step"] for e in openings if e["accept"] and e["step"]-e["prior"]>1})
    unguarded=sorted({e["step"] for e in openings})
    g=guarded[0] if guarded else limit
    if g!=original["guarded"]:
        raise ValueError("Changed release rule")
    proposal=min(g,120)
    # Manual task semantics, no lookup of achieved simulator state.
    goal=g if task in ("StackSingleBookShelf","StackTwoBlocks","CubeHandover") else (limit if task=="PackBox" else 120)
    return dict(deadline=limit,historical=timer,step120=120,guarded=g,
                second_guard=guarded[1] if len(guarded)>1 else limit,
                second_open=unguarded[1] if len(unguarded)>1 else limit,
                first_guard_or_120=proposal,first_guard_or_half=min(g,limit//2),
                first_guard_or_task_timer=min(g,timer),always_wait=proposal+40,manual_goal=goal,
                **{f"cap_{i}":min(g,limit*i//10) for i in FRACTIONS})


def times(r):
    return sorted({40,80,120,160,200,*r.values()})


def decision_steps(r):
    return sorted({40,80,120,160,r["first_guard_or_120"]})
