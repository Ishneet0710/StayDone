"""Per logged attempt: (1) persistent success: stop at N=250, freeze 100; (2) fork at S = first step where success has held 10 consecutive
steps: branch B = replay to S, freeze 100. Checks the replayed prefix against the logged success trace (exactness).
usage: replay_all.py --traces DIR --out FILE.jsonl [--shard k --nshard n] [--tags a,b]"""
import argparse, sys, glob, json, os
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/rho/glue")
import replay_lib as RL
ap = argparse.ArgumentParser(); ap.add_argument("--traces", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--tags", default=""); ap.add_argument("--N", type=int, default=250)
a = ap.parse_args()
N = a.N
out = Path(a.out); done = set()
if out.exists(): done = {json.loads(l)["tag"] for l in open(out)}
def stop_step(s, k=10):
    c = 0
    for i, x in enumerate(s):
        c = c + 1 if x else 0
        if c >= k: return i + 1
    return None
files = sorted(glob.glob(a.traces + "/*.npz"))
if a.tags: files = [f for f in files if Path(f).stem in a.tags.split(",")]
with open(out, "a") as fo:
    for f in files[a.shard::a.nshard]:
        tag = Path(f).stem
        if tag in done: continue
        task, seed, _ = tag.rsplit("_", 2)
        z = np.load(f); acts, ref = z["actions"], z["succ"]
        r = {"tag": tag, "task": task, "family": task, "N": N, "len": len(acts)}
        if len(acts) >= N:
            q = RL.stop_hold(task, seed, acts, N)
            r["N_exact"] = bool(np.array_equal(q.pop("prefix_trace"), ref[:N])); r["persist"] = q
        S = stop_step(ref); r["S"] = S
        if S is not None:
            q = RL.stop_hold(task, seed, acts, S)
            r["fork_exact"] = bool(np.array_equal(q.pop("prefix_trace"), ref[:S])); r["forkB"] = q
        fo.write(json.dumps(r) + "\n"); fo.flush()
