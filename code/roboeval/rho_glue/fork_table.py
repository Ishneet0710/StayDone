"""Same-state hold fork at S = first step where success has held 10 consecutive steps. A = logged continuation read at S+100 (ended early by env.fail = lost; S+100 beyond the
375-step horizon = excluded). B = replay to S then 100-step freeze, read at the hold end. 2x2 per task."""
import json, numpy as np, collections, sys
from pathlib import Path
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/rho/glue")
from common_rho import *
split = sys.argv[1] if len(sys.argv) > 1 else "test"
R = Path("/mnt/nas/ishneet/qplan/roboeval/rho/runs/coll") / split
rep = [json.loads(l) for l in open(R / "replay_all.jsonl")]
tab = collections.defaultdict(collections.Counter)
for r in rep:
    t = r["task"]; c = tab[t]; c["n"] += 1
    if r["S"] is None: c["excl_no_stop"] += 1; continue
    S = r["S"]; s = np.load(R / "trace" / (r["tag"] + ".npz"))["succ"]
    if len(s) >= S + 100: A = int(s[S + 99])
    elif len(s) < H: A = 0; c["A_lost_by_fail_end"] += 1
    else: c["excl_horizon_short"] += 1; continue
    B = int(r["forkB"]["end"]); c[f"A{A}B{B}"] += 1; c["elig"] += 1; c["B_all100"] += int(r["forkB"]["all_hold"])
print(f"{'task':28s}{'n':>5s}{'no-stop':>8s}{'horiz-short':>12s}{'elig':>6s} | {'A held,B held':>14s}{'A held,B lost':>14s}{'A lost,B held':>14s}{'A lost,B lost':>14s} | {'A held%':>8s}{'B held%':>8s}")
tot = collections.Counter()
for t in TASKS + ["ALL"]:
    c = tot if t == "ALL" else tab.get(t)
    if c is None: continue
    if t != "ALL": tot.update(c)
    e = max(1, c["elig"])
    print(f"{t:28s}{c['n']:5d}{c['excl_no_stop']:8d}{c['excl_horizon_short']:12d}{c['elig']:6d} | {c['A1B1']:14d}{c['A1B0']:14d}{c['A0B1']:14d}{c['A0B0']:14d} | {100*(c['A1B1']+c['A1B0'])/e:8.1f}{100*(c['A1B1']+c['A0B1'])/e:8.1f}")
print("replay exactness: N-prefix", sum(r.get("N_exact", True) for r in rep), "/", len(rep), " fork-prefix", sum(r.get("fork_exact", True) for r in rep), "/", len(rep))
json.dump({k: dict(v) for k, v in tab.items()}, open(R / "fork_table.json", "w"), indent=1)
