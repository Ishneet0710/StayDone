"""Loss kinds on a split (4 tasks with clause logging). First loss = first step with success 0 after first success.
Kinds (priority): displaced = object moved >= 2 cm between first success and first loss; reengage = otherwise and only the
grasp clause(s) changed (object in place); contact_flicker = otherwise (object in place, an object-contact clause broke).
Also: first losses regained within <10 steps (debounced flicker). Two denominators: attempts that ever lost the goal,
and attempts not holding at the normal limit N."""
import numpy as np, glob, sys, collections
from pathlib import Path
split = sys.argv[1] if len(sys.argv) > 1 else "test"
D = f"/mnt/nas/ishneet/qplan/roboeval/runs/coll/{split}/trace"
BUD = {"LiftPot": 10, "StackTwoBlocks": 20, "CubeHandover": 20, "PickSingleBookFromTable": 15}
POS = {"StackTwoBlocks": (3, 6), "CubeHandover": (0, 3), "PickSingleBookFromTable": (0, 3), "LiftPot": (0, 3)}
def obj_clause(fam, cl):
    if fam == "StackTwoBlocks": return bool(any(cl[:3]))
    if fam == "CubeHandover": return bool(cl[2])
    if fam == "PickSingleBookFromTable": return bool(any(cl[:3]))
    return bool(any(cl[:4]))
res = collections.defaultdict(lambda: collections.Counter())
for f in sorted(glob.glob(D + "/*.npz")):
    tag = Path(f).stem; fam = tag.rsplit("_", 2)[0]
    if fam not in BUD: continue
    z = np.load(f); s = z["succ"]; N = BUD[fam] * 20; c = res[fam]; c["n"] += 1
    holdN = len(s) >= N and s[N - 1] == 1
    c["not_hold_N"] += int(not holdN)
    if not s.any():
        c["never_reached"] += 1; c["nh_never_reached"] += int(not holdN); continue
    fs = int(np.argmax(s)); lost = np.where(s[fs:] == 0)[0]
    if len(lost) == 0: c["no_loss"] += 1; continue
    l = fs + int(lost[0]); c["ever_lost"] += 1
    a, b = POS[fam]; d = float(np.linalg.norm(z["objpos"][l, a:b] - z["objpos"][fs, a:b]))
    kind = "displaced" if d >= 0.02 else ("contact_flicker" if obj_clause(fam, z["clauses"][l]) else "reengage")
    c[kind] += 1
    regain = np.where(s[l:] == 1)[0]
    if len(regain) and regain[0] < 10: c["lost_regained_lt10"] += 1
    if not holdN:
        c["nh_" + kind] += 1
for k, v in [("denominator A: attempts that ever lost the goal", ["displaced", "reengage", "contact_flicker"]),
             ("denominator B: attempts not holding at N", ["nh_displaced", "nh_reengage", "nh_contact_flicker", "nh_never_reached"])]:
    print("\n" + k)
    print(f"{'task':26s}{'n':>5s}{'denom':>7s}" + "".join(f"{x:>20s}" for x in v))
    tot = collections.Counter()
    for fam, c in list(res.items()) + [("ALL", None)]:
        if c is None: c = tot
        else: tot.update(c)
        den = c["ever_lost"] if k.startswith("denominator A") else c["not_hold_N"]
        print(f"{fam:26s}{c['n']:5d}{den:7d}" + "".join(f"{c[x]:20d}" for x in v))
print("\nfirst losses regained within <10 steps (debounce):", {f: f"{c['lost_regained_lt10']}/{c['ever_lost']}" for f, c in res.items()})
