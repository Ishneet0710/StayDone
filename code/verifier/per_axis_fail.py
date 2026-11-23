"""LIT-style per-axis table + Force2Act-style failure-mode counts on fresh 350x3 ("success that persists" = success after the 100-step
hold). Controllers (locked thresholds, grid_thresholds.json): Base = one attempt to the 520 cap (+hold), averaged over the 3 attempts
(= order-averaged first attempt); Clock + Robometer (grid challenger readout: FastWAM prog, pi0.5 succ); StayDone stop + accept.
Order-averaged over the 6 attempt orders. Failure modes are order-averaged expected counts out of 350, mutually exclusive, assigned
in this priority: policy failure (no attempt reaches success by 520) > early stop (returned attempt stopped before its own first
success) > wrong accept (attempt accepted by the acceptor, failed after the hold) > missed (returned a failed attempt although some
attempt reached success)."""
import json, sys, itertools
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from grid import stop_time, rbm
ORD = list(itertools.permutations(range(3)))
TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text()); HD = Q / "data/checks/fresh_hold"
SNAME = {"verifier": "staydone", "pertaskT": "pertask_T", "fixed520": "fixed520"}
RBM = {"fastwam": "robometer_prog", "pi05": "robometer_succ"}
AX = {r["task_id"]: r["axis"].replace("_", " ") for r in FRESH}
AXES = sorted(set(AX.values()))


def main():
    tab, fail = [], []
    res = {}
    for pol in ("fastwam", "pi05"):
        lg = {tuple(map(int, k.split("_"))): {int(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
        tr = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        hold = {k: json.loads((HD / pol / (f"{k[0]}.json" if k[1] == 0 else f"{k[0]}_t{k[1]}.json")).read_text()) for k in tr}
        inst = sorted({t for (t, k) in tr if all((t, j) in tr for j in range(3))})
        reach = {k: bool(tr[k][:520].any()) for k in tr}; first = {k: (int(tr[k][:520].argmax()) + 1 if reach[k] else 10**9) for k in tr}
        ctrls = {"Base (one attempt, 520 cap)": ("fixed520", "blind"), "Clock + Robometer": ("pertaskT", RBM[pol]), "StayDone": ("verifier", "verifier")}
        R = {}
        for name, (s, a) in ctrls.items():
            thr = -np.inf if a == "blind" else TH[f"{pol}|{s}|{a}"]["thr"]
            per = {i: 0.0 for i in inst}; fm = {"success": 0.0, "policy failure": 0.0, "early stop": 0.0, "wrong accept": 0.0, "missed": 0.0}
            for o in ORD:
                for i in inst:
                    for n, j in enumerate(o):
                        k = (i, j); tau = stop_time(pol, s, k, lg)
                        if a == "blind": sc = np.inf
                        elif a == "verifier": sc = lg[k][tau]
                        else: sc = rbm(pol, "fresh", k, tau, "prog_last" if a == "robometer_prog" else "succ_last")
                        acc = sc > thr
                        if acc or n == 2: break
                    if a == "blind": acc = True
                    h = hold[k][SNAME[s]]; assert h["stop"] == tau; y = bool(h["success_after_hold"]); per[i] += y / 6
                    if y: fm["success"] += 1 / 6
                    elif not any(reach[(i, jj)] for jj in range(3)): fm["policy failure"] += 1 / 6
                    elif reach[k] and first[k] > tau: fm["early stop"] += 1 / 6
                    elif a != "blind" and acc: fm["wrong accept"] += 1 / 6
                    else: fm["missed"] += 1 / 6
            R[name] = dict(per=per, fm=fm)
        res[pol] = (R, inst)
        fail.append(f"\n[{pol}] fresh 350 instances x 3 attempts, order-averaged expected counts out of 350 (success after the 100-step hold)")
        fail.append(f"  {'controller':28s} {'success':>8s} {'policy failure':>15s} {'early stop':>11s} {'wrong accept':>13s} {'missed':>8s}")
        for name, r in R.items():
            f_ = r["fm"]; fail.append(f"  {name:28s} {f_['success']:8.1f} {f_['policy failure']:15.1f} {f_['early stop']:11.1f} {f_['wrong accept']:13.1f} {f_['missed']:8.1f}")
        fail.append("  (Base has no stop or accept decision: every failed Base run in which some attempt reached success is 'missed'. 'policy failure'"
                    " varies by <=1 across controllers because a few attempts first succeed during the hold.)")
    # per-axis table
    tab.append("LIT-style main table: fresh 350 instances x 3 attempts per policy; success that persists (after the 100-step hold), %, order-averaged.")
    tab.append("Columns per policy: Base (one attempt to the 520 cap, no flag) | Clock + Robometer (grid challenger) | StayDone | Δ(StayDone − Base) | Δ(StayDone − Clock+Robometer)")
    hdr = f"{'axis':22s} | " + " | ".join(f"{p:^46s}" for p in ("FastWAM", "pi0.5"))
    tab.append(hdr); wins, worst = 0, (0, None)
    for ax in AXES + ["Overall"]:
        cells = []
        for pol in ("fastwam", "pi05"):
            R, inst = res[pol]; I = [i for i in inst if ax == "Overall" or AX[i] == ax]
            b, c, sdn = (100 * np.mean([R[n]["per"][i] for i in I]) for n in ("Base (one attempt, 520 cap)", "Clock + Robometer", "StayDone"))
            cells.append(f"{b:6.2f} {c:6.2f} {sdn:6.2f} {sdn-b:+6.2f} {sdn-c:+6.2f} (n={len(I)})")
            if ax != "Overall":
                wins += sdn > c
                if sdn - c < worst[0]: worst = (sdn - c, f"{ax}, {pol}")
        tab.append(f"{ax:22s} | " + " | ".join(cells))
    tab.append(f"StayDone improves over Clock + Robometer in {wins} of 14 axis-policy comparisons; largest decrease {worst[0]:+.2f} ({worst[1]})" if worst[1] else
               f"StayDone improves over Clock + Robometer in {wins} of 14 axis-policy comparisons; no decrease")
    (V / "crossfit2" / "per_axis_table.txt").write_text("\n".join(tab) + "\n")
    (V / "crossfit2" / "failure_modes.txt").write_text("Failure modes (Force2Act Table 4 style). " + __doc__.split("Failure modes are")[1].strip() + "\n" + "\n".join(fail) + "\n")
    print("\n".join(tab)); print("\n".join(fail))


if __name__ == "__main__":
    main()
