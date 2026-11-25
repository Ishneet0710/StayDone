"""Same-state hold test: fork each attempt at S = first step where success has held 10 consecutive steps.
Branch A: logged continuation, success at S+100 (attempts that ended early by env.fail before S+100 count as lost).
Branch B: replay to S then freeze 100 steps, success at hold end. Eligible = stop reached and A readable."""
import json, numpy as np, collections, sys
from pathlib import Path
split = sys.argv[1] if len(sys.argv) > 1 else "test"
R = Path("/mnt/nas/ishneet/qplan/roboeval/runs/coll") / split
rep = [json.loads(l) for l in open(R / "replay_all.jsonl")]
tab = collections.defaultdict(lambda: collections.Counter())
for r in rep:
    fam = r["family"]; c = tab[fam]; c["n"] += 1; N = r["N"]; H = int(round(1.5 * N))
    if r["S"] is None: c["excl_no_stop"] += 1; continue
    S = r["S"]; s = np.load(R / "trace" / (r["tag"] + ".npz"))["succ"]
    if len(s) >= S + 100: A = int(s[S + 99])
    elif len(s) < H: A = 0; c["A_lost_by_fail_end"] += 1       # ended early (env.fail) before S+100
    else: c["excl_horizon_short"] += 1; continue
    B = int(r["forkB"]["end"])
    c[f"A{A}B{B}"] += 1; c["elig"] += 1; c["B_all100"] += int(r["forkB"]["all_hold"])
print(f"{'task':26s}{'n':>5s}{'no-stop':>8s}{'horiz-short':>12s}{'elig':>6s} | {'A held,B held':>14s}{'A held,B lost':>14s}{'A lost,B held':>14s}{'A lost,B lost':>14s} | {'A held%':>8s}{'B held%':>8s}")
tot = collections.Counter()
for fam, c in list(tab.items()) + [("ALL", None)]:
    if c is None: c = tot
    else: tot.update(c)
    e = max(1, c["elig"])
    print(f"{fam:26s}{c['n']:5d}{c['excl_no_stop']:8d}{c['excl_horizon_short']:12d}{c['elig']:6d} | {c['A1B1']:14d}{c['A1B0']:14d}{c['A0B1']:14d}{c['A0B0']:14d} | {100*(c['A1B1']+c['A1B0'])/e:8.1f}{100*(c['A1B1']+c['A0B1'])/e:8.1f}")
print("replay exactness: N-prefix", sum(r.get("N_exact", True) for r in rep), "/", len(rep), " fork-prefix", sum(r.get("fork_exact", True) for r in rep), "/", len(rep))
json.dump({k: dict(v) for k, v in tab.items()}, open(R / "fork_table.json", "w"), indent=1)
