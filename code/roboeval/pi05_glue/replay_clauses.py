"""Replay every logged attempt fully (exact), record per-step clauses/object state for ALL 8 tasks and verify that the
replayed success equals the logged one and that clauses reproduce it. out: runs/coll/<split>/clauses/<tag>.npz + jsonl audit."""
import argparse, sys, glob, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/glue")
import replay_lib as RL
from clauses import clause_row, success_from_clauses
ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
a = ap.parse_args()
R = Path("/mnt/nas/ishneet/qplan/roboeval/runs/coll") / a.split
(R / "clauses").mkdir(exist_ok=True)
get = RL.make_envs_factory()
aud = R / f"clauses_audit_{a.shard}.jsonl"; done = set()
if aud.exists(): done = {json.loads(l)["tag"] for l in open(aud)}
with open(aud, "a") as fo:
    for f in sorted(glob.glob(str(R / "trace/*.npz")))[a.shard::a.nshard]:
        tag = Path(f).stem
        if tag in done: continue
        fam, seed, _ = tag.rsplit("_", 2); z = np.load(f); acts, ref = z["actions"], z["succ"]
        env = get(fam); env.reset(seed=int(seed))
        tr, cl, op = [], [], []
        for act in acts:
            env.step(act); tr.append(int(bool(env.success))); c, o = clause_row(env, fam); cl.append(c); op.append(o)
        tr = np.asarray(tr, np.uint8); cl = np.asarray(cl, np.float32)
        cs = np.array([success_from_clauses(fam, c) for c in cl], np.uint8)
        np.savez_compressed(R / "clauses" / f"{tag}.npz", clauses=cl, objpos=np.asarray(op, np.float32), succ_replay=tr)
        fo.write(json.dumps({"tag": tag, "family": fam, "len": len(acts), "replay_exact": bool(np.array_equal(tr, ref)), "n_mismatch": int((tr != ref).sum()),
                             "clause_matches_success": bool(np.array_equal(cs, tr)), "n_clause_mismatch": int((cs != tr).sum())}) + "\n"); fo.flush()
