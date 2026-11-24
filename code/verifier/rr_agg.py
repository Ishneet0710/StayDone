"""(b) aggregate release-and-retract: order-averaged success of the returned attempts at the stop, after the 100-step still hold
(fresh_hold), and after open-gripper + ~5 cm lift + 100-step hold (release_retract)."""
import json, numpy as np
from pathlib import Path
Q = Path("/mnt/nas/ishneet/qplan"); V = Q / "verifier"; HD = Q / "data/checks/fresh_hold"; RR = Q / "data/checks/release_retract"
out = []
for pol in ("fastwam", "pi05"):
    J = json.load(open(V / f"rr_jobs_{pol}.json"))
    for nm, hn in (("staydone", "staydone"), ("timer_judge", "pertask_T")):
        w = J[nm]["weight"]; n = J[nm]["n_inst"]; S = dict(stop=0, hold=0, rr=0); mis = 0; lifts = []; cond = [0, 0]
        for key, wt in w.items():
            t, k = map(int, key.split("_"))
            r = json.load(open(RR / nm / pol / f"{t}_t{k}.json"))
            h = json.load(open(HD / pol / (f"{t}.json" if k == 0 else f"{t}_t{k}.json")))[hn]["success_after_hold"]
            S["stop"] += wt * r["success_at_stop"]; S["hold"] += wt * h; S["rr"] += wt * r["success_after_release_retract"]
            mis += not r["replay_matches_log"]; lifts.append(r["lift_m"])
            if h: cond[0] += wt; cond[1] += wt * r["success_after_release_retract"]
        lab = {"staydone": "StayDone stop + accept", "timer_judge": f"timer + {J['judge'] if pol == 'fastwam' else 'Robometer succ'}"}[nm]
        s = f"{pol:8s} {lab:40s} at stop {100*S['stop']/n:6.2f} | after hold {100*S['hold']/n:6.2f} | after release-retract {100*S['rr']/n:6.2f} | " \
            f"kept of after-hold successes {100*cond[1]/max(cond[0],1e-9):5.1f}% | attempts replayed {len(w)}, replay mismatches {mis}, median lift {100*np.median(lifts):.1f} cm"
        print(s); out.append(s)
(V / "crossfit2" / "release_retract.txt").write_text("\n".join(out))
