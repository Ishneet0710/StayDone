"""Q1 numbers on a split (default test), LIBERO Table II definitions, adapted to RoboEval (normal limit N, horizon 1.5N).
Reads runs/coll/<split>/trace/*.npz (+ replay_hold jsonl for 'persistent success, no flag')."""
import numpy as np, glob, json, sys, collections
from pathlib import Path
split = sys.argv[1] if len(sys.argv) > 1 else "test"
R = Path("/mnt/nas/ishneet/qplan/roboeval/runs/coll") / split
BUD = {"LiftPot": 10, "LiftTray": 10, "StackTwoBlocks": 20, "StackSingleBookShelf": 40, "CubeHandover": 20, "PackBox": 20, "PickSingleBookFromTable": 15, "RotateValve": 20}
rep = {}
rf = R / "replay_all.jsonl"
if rf.exists():
    for l in open(rf):
        d = json.loads(l); rep[d["tag"]] = d
def runs(s):
    out = []; c = 0
    for i, x in enumerate(list(s) + [0]):
        if x: c += 1
        else:
            if c: out.append((i - c, c))
            c = 0
    return out   # (start, length)
rows = collections.defaultdict(lambda: collections.Counter())
for f in sorted(glob.glob(str(R / "trace/*.npz"))):
    tag = Path(f).stem; fam = tag.rsplit("_", 2)[0]
    s = np.load(f)["succ"].astype(np.uint8); N = BUD[fam] * 20; H = int(round(1.5 * N))
    s = np.concatenate([s, np.zeros(max(0, H - len(s)), np.uint8)])[:H]   # early end (env.fail) = goal lost, padded with 0
    c = rows[fam]; c["n"] += 1
    c["reached_N"] += int(s[:N].any())
    c["holds_at_N"] += int(s[N - 1])
    r = rep.get(tag)
    if r is not None:
        c["rep_n"] += 1
        if "persist" in r:
            q = r["persist"]; c["persist"] += int(q["end"]); c["p_stop"] += int(q["pred_at_stop"]); c["p_all"] += int(q["all_hold"]); c["rep_exact"] += int(r["N_exact"]); c["rep_ok"] += 1
    c["reached_H"] += int(s.any())
    rl = runs(s)
    c["held50"] += int(any(l >= 50 for _, l in rl))
    c["flicker"] += int(s.any() and not any(l >= 10 for _, l in rl))
    c["held25_lost"] += int(any(l >= 25 and st + l < H for st, l in rl))
cols = [("reached_N", "reached by N"), ("p_stop", "pred true at stop N"), ("p_all", "true through hold"), ("persist", "true at hold end (primary)"), ("reached_H", "reached by 1.5N"), ("held50", "held 50"), ("flicker", "reached never held 10"), ("held25_lost", "held 25 then lost"), ("holds_at_N", "success flag-free state at N (log)")]
tot = collections.Counter()
print(f"split={split}; % of attempts")
print(f"{'task':26s}{'n':>5s}" + "".join(f"{c[1][:22]:>24s}" for c in cols))
for fam in list(rows) + ["ALL"]:
    c = tot if fam == "ALL" else rows[fam]
    if fam != "ALL": tot.update(c)
    n = c["n"]
    cells = []
    for k, _ in cols:
        den = c["rep_n"] if k in ("persist", "p_stop", "p_all") else n
        cells.append(f"{100 * c[k] / max(1, den):24.1f}")
    print(f"{fam:26s}{n:5d}" + "".join(cells))
print("replay: exact first-N traces", tot["rep_exact"], "of", tot["rep_ok"], "; attempts that ended before N (env.fail) count as not persistent:", tot["rep_n"] - tot["rep_ok"])
json.dump({k: dict(v) for k, v in rows.items()}, open(R / "q1.json", "w"), indent=1)
