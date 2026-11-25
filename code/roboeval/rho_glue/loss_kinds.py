"""Loss kinds with a 10-step debounce on a split (all 8 tasks).
stable hold = first run of >=10 consecutive success steps. flicker = goal reached but never held 10 steps.
debounced loss = first step the flag drops after a >=10-step run. Kinds of a debounced loss: displaced = object moved >=2 cm between the start of the stable run
and the loss (pack_box/rotate_valve: no metres, 'displaced' = an object-state clause (flap/valve) violated); grasp_reengage = object in place and only grasp clauses violated;
in_place_contact = object in place and an object-contact clause violated.
Denominator A: attempts that ever lost the goal (flicker + debounced loss). Denominator B: attempts not holding at 250 (flag 0 at step 250, incl. early fail)."""
import numpy as np, glob, sys, collections
from pathlib import Path
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/rho/glue")
from common_rho import *
split = sys.argv[1] if len(sys.argv) > 1 else "test"
D = f"/mnt/nas/ishneet/qplan/roboeval/rho/runs/coll/{split}/trace"
res = collections.defaultdict(collections.Counter)
for f in sorted(glob.glob(D + "/*.npz")):
    tag = Path(f).stem; task = tag.rsplit("_", 2)[0]
    z = np.load(f); s = z["succ"]; c = res[task]; c["n"] += 1
    sp = padded(s); notholdN = not sp[N - 1]; c["not_hold_N"] += int(notholdN)
    rl = runs(s); kind = None
    if not s.any(): kind = "never_reached"
    else:
        stable = [(st, l) for st, l in rl if l >= 10]
        if not stable: kind = "flicker"
        else:
            st, l = stable[0]; lossi = st + l
            if lossi >= len(s):
                kind = "no_loss" if len(s) >= H else "lost_by_env_fail"   # run reached the end; early end by fail counts as a loss (no state)
                if kind == "lost_by_env_fail": kind = "displaced"  # env.fail = object dropped on the floor
            else:
                dd = disp(task, z["objpos"], st, lossi); v = viol(task, z["clauses"][lossi]); objv = any(not g for _, g in v)
                if dd is not None: kind = "displaced" if dd >= 0.02 else ("in_place_contact" if objv else "grasp_reengage")
                else: kind = "displaced" if objv else "grasp_reengage"
    c[kind] += 1
    if kind in ("flicker", "displaced", "grasp_reengage", "in_place_contact"):
        c["ever_lost"] += 1
        if notholdN: c["nh_" + kind] += 1
    elif notholdN: c["nh_" + kind] += 1
K = ["displaced", "grasp_reengage", "in_place_contact", "flicker"]
for name, den, pre in [("Denominator A: attempts that ever lost the goal (flicker or debounced loss)", "ever_lost", ""), ("Denominator B: attempts not holding at step 250", "not_hold_N", "nh_")]:
    print("\n" + name)
    print(f"{'task':28s}{'n':>5s}{'denom':>7s}" + "".join(f"{x:>18s}" for x in K) + f"{'(B also: never_reached)':>25s}")
    tot = collections.Counter()
    for t in TASKS + ["ALL"]:
        c = tot if t == "ALL" else res.get(t)
        if c is None: continue
        if t != "ALL": tot.update(c)
        dn = c[den]
        print(f"{t:28s}{c['n']:5d}{dn:7d}" + "".join(f"{c[pre+k]:>11d} ({100*c[pre+k]/max(1,dn):3.0f}%)" for k in K) + (f"{c['nh_never_reached']:>25d}" if pre else ""))
