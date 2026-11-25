"""Loss kinds on a split, all 8 tasks (clauses from exact replay: runs/coll/<split>/clauses). First loss = first step with
success 0 after first success. Kinds, in priority order:
  displaced        : the object moved >= 2 cm between first success and first loss (LiftPot, LiftTray, Stack*, Cube, Pick*);
                     for PackBox / RotateValve (articulated state, no grasp clause) any loss is 'displaced' = the state reverted.
  reengage         : object in place (<2 cm), only grasp clause(s) changed (robot re-engages a finished task)
  contact_flicker  : object in place, an object-contact clause broke
Debounce: also reports first losses regained within <10 steps. Two denominators as requested."""
import numpy as np, glob, sys, collections
from pathlib import Path
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/glue")
from clauses import OBJ_CLAUSES, GRASP_CLAUSES
split = sys.argv[1] if len(sys.argv) > 1 else "test"
R = Path(f"/mnt/nas/ishneet/qplan/roboeval/runs/coll/{split}")
BUD = {"LiftPot": 10, "LiftTray": 10, "StackTwoBlocks": 20, "StackSingleBookShelf": 40, "CubeHandover": 20, "PackBox": 20, "PickSingleBookFromTable": 15, "RotateValve": 20}
ARTIC = {"PackBox", "RotateValve"}
def disp(fam, op, fs, l):
    if fam in ARTIC: return None
    if fam == "StackTwoBlocks": return max(float(np.linalg.norm(op[l, i:i + 3] - op[fs, i:i + 3])) for i in (0, 3))
    return float(np.linalg.norm(op[l, :3] - op[fs, :3]))
def viol(fam, cl):  # (object clause violated, grasp clause violated)
    if fam == "CubeHandover":
        r, l, tab, ig = cl; recv, giv = (r, l) if ig == 1 else (l, r)
        return bool(tab), bool((not recv) or giv)
    return bool(any(cl[i] for i in OBJ_CLAUSES[fam])), bool(any(cl[i] for i in GRASP_CLAUSES[fam]))
res = collections.defaultdict(collections.Counter)
for f in sorted(glob.glob(str(R / "trace/*.npz"))):
    tag = Path(f).stem; fam = tag.rsplit("_", 2)[0]
    s = np.load(f)["succ"]; z = np.load(R / "clauses" / f"{tag}.npz"); N = BUD[fam] * 20; c = res[fam]; c["n"] += 1
    holdN = len(s) >= N and s[N - 1] == 1
    c["not_hold_N"] += int(not holdN)
    if not s.any(): c["never_reached"] += 1; c["nh_never_reached"] += int(not holdN); continue
    fs = int(np.argmax(s)); lost = np.where(s[fs:] == 0)[0]
    if len(lost) == 0: c["no_loss"] += 1; continue
    l = fs + int(lost[0]); c["ever_lost"] += 1
    d = disp(fam, z["objpos"], fs, l); ob, gr = viol(fam, z["clauses"][l])
    if fam in ARTIC: kind = "displaced"
    elif d >= 0.02: kind = "displaced"
    elif ob: kind = "contact_flicker"
    else: kind = "reengage"
    c[kind] += 1
    rg = np.where(s[l:] == 1)[0]
    if len(rg) and rg[0] < 10: c["regained_lt10"] += 1
    if not holdN: c["nh_" + kind] += 1
for title, keys, dk in [("denominator A: attempts that ever lost the goal", ["displaced", "reengage", "contact_flicker"], "ever_lost"),
                        ("denominator B: attempts not holding at the normal limit N", ["nh_displaced", "nh_reengage", "nh_contact_flicker", "nh_never_reached"], "not_hold_N")]:
    print("\n" + title); print(f"{'task':26s}{'n':>5s}{'denom':>7s}" + "".join(f"{k:>20s}" for k in keys))
    tot = collections.Counter()
    for fam in list(BUD) + ["ALL"]:
        c = tot if fam == "ALL" else res[fam]
        if fam != "ALL": tot.update(c)
        print(f"{fam:26s}{c['n']:5d}{c[dk]:7d}" + "".join(f"{c[k]:20d}" for k in keys))
print("\nfirst losses regained <10 steps:", {f: f"{c['regained_lt10']}/{c['ever_lost']}" for f, c in res.items()})
import json; json.dump({k: dict(v) for k, v in res.items()}, open(R / "loss_kinds.json", "w"), indent=1)
