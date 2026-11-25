"""Q1 numbers on a split (default test), per task + overall, % of attempts. N=250, H=375. Needs runs/coll/<split>/trace and replay_all.jsonl (persistent success)."""
import numpy as np, glob, json, sys, collections
from pathlib import Path
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/rho/glue")
from common_rho import *
split = sys.argv[1] if len(sys.argv) > 1 else "test"
R = Path("/mnt/nas/ishneet/qplan/roboeval/rho/runs/coll") / split
rep = {}
if (R / "replay_all.jsonl").exists():
    for l in open(R / "replay_all.jsonl"):
        d = json.loads(l); rep[d["tag"]] = d
rows = collections.defaultdict(collections.Counter)
for f in sorted(glob.glob(str(R / "trace/*.npz"))):
    tag = Path(f).stem; task = tag.rsplit("_", 2)[0]
    s = padded(np.load(f)["succ"]); c = rows[task]; c["n"] += 1
    c["reached_N"] += int(s[:N].any()); c["holds_at_N"] += int(s[N - 1]); c["reached_H"] += int(s.any())
    r = rep.get(tag); 
    if r is not None and "persist" in r:
        q = r["persist"]; c["persist"] += int(q["end"]); c["p_stop"] += int(q["pred_at_stop"]); c["p_all"] += int(q["all_hold"]); c["rep_exact"] += int(r["N_exact"]); c["rep_ok"] += 1
    rl = runs(s)
    c["held50"] += int(any(l >= 50 for _, l in rl))
    c["flicker"] += int(s.any() and not any(l >= 10 for _, l in rl))
    c["held25_lost"] += int(any(l >= 25 and st + l < H for st, l in rl))
cols = [("reached_N", "reached by 250"), ("p_stop", "pred true at stop 250"), ("p_all", "true through hold"), ("persist", "PERSISTENT (true at hold end)"), ("holds_at_N", "flag at 250 (log)"),
        ("reached_H", "reached by 375"), ("held50", "held 50"), ("flicker", "reached never held 10"), ("held25_lost", "held 25 then lost")]
tot = collections.Counter()
print(f"split={split}; % of attempts (persistent columns: % of attempts that ran to 250 and were replayed; attempts ending early by env.fail are counted as not persistent)")
print(f"{'task':28s}{'n':>5s}" + "".join(f"{c[1][:24]:>26s}" for c in cols))
for t in TASKS + ["ALL"]:
    c = tot if t == "ALL" else rows.get(t)
    if c is None: continue
    if t != "ALL": tot.update(c)
    n = c["n"]
    print(f"{t:28s}{n:5d}" + "".join(f"{100*c[k]/max(1,n):26.1f}" for k, _ in cols))
print("replay N-prefix exact:", tot["rep_exact"], "of", tot["rep_ok"], "; attempts ended early (env.fail) before 250:", tot["n"] - tot["rep_ok"])
json.dump({k: dict(v) for k, v in rows.items()}, open(R / "q1.json", "w"), indent=1)
