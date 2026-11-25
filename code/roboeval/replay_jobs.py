"""StayDone/RoboEval: replay + 100-step freeze at given stop steps (locked protocol sec. 2), using the collection agents' replay_lib.
usage: replay_jobs.py POLICY(pi05|rho) JOBS.json OUT.jsonl SHARD NSHARD
jobs: [{"split": "train|val|test", "tag": ..., "S": stop_step}] ; out rows: {split, tag, S, pred_at_stop, all_hold, end, exact, secs}"""
import sys, json, time
from pathlib import Path
import numpy as np
pol, jf, of, sh, ns = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
R = Path("/mnt/nas/ishneet/qplan/roboeval"); D = R / "runs/coll" if pol == "pi05" else R / "rho/runs/coll"
if pol == "pi05":
    sys.path.insert(0, str(R / "glue")); import replay_lib as RL; get = RL.make_envs_factory()
    run = lambda fam, seed, acts, S: RL.stop_hold(get(fam), seed, acts, S)
else:
    sys.path.insert(0, str(R / "rho/glue")); import replay_lib as RL
    run = lambda fam, seed, acts, S: RL.stop_hold(fam, seed, acts, S)
jobs = json.load(open(jf))[sh::ns]
done = set()
if Path(of).exists(): done = {(r["split"], r["tag"], r["S"]) for r in map(json.loads, open(of))}
with open(of, "a") as fo:
    for j in jobs:
        if (j["split"], j["tag"], j["S"]) in done: continue
        t0 = time.time(); fam, seed, _ = j["tag"].rsplit("_", 2)
        z = np.load(D / j["split"] / "trace" / f"{j['tag']}.npz"); acts, ref = z["actions"], z["succ"]
        S = int(j["S"])
        if S > len(acts): fo.write(json.dumps(dict(j, error="S beyond logged actions")) + "\n"); fo.flush(); continue
        q = run(fam, seed, acts, S); pt = q.pop("prefix_trace")
        fo.write(json.dumps(dict(split=j["split"], tag=j["tag"], S=S, pred_at_stop=q["pred_at_stop"], all_hold=q["all_hold"], end=q["end"],
                                 exact=bool(np.array_equal(pt, ref[:S])), secs=round(time.time() - t0, 2))) + "\n"); fo.flush()
