"""Jiafei-level review, analysis 2: concentration. Per base task (10 rows) and excluding pi0.5's two dominant undo tasks (5 = book in
caddy, 6 = white mug + pudding), for both policies, fresh 350x3 after the hold, order-averaged: Base (one attempt to 520), Clock +
Robometer (grid challenger), Clock + StayDone accept, StayDone stop + accept. Also the held-out reached-vs-successful gap at 520 with and
without tasks 5 and 6."""
import json, sys, itertools
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from grid import stop_time, rbm
ORD = list(itertools.permutations(range(3)))
TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text()); HD = Q / "data/checks/fresh_hold"
SN = {"verifier": "staydone", "pertaskT": "pertask_T", "fixed520": "fixed520"}; RK = {"fastwam": "robometer_prog", "pi05": "robometer_succ"}
out = []; P = lambda s: (print(s, flush=True), out.append(s))
for pol in ("fastwam", "pi05"):
    lg = {tuple(map(int, k.split("_"))): {int(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
    tr = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
    hold = {k: json.loads((HD / pol / (f"{k[0]}.json" if k[1] == 0 else f"{k[0]}_t{k[1]}.json")).read_text()) for k in tr}
    inst = sorted({t for (t, k) in tr if all((t, j) in tr for j in range(3))})
    ctrl = {"Base": ("fixed520", "blind"), "Clock+Robometer": ("pertaskT", RK[pol]), "Clock+StayDone accept": ("pertaskT", "verifier"), "StayDone stop+accept": ("verifier", "verifier")}
    per = {}
    for nm, (s, a) in ctrl.items():
        d = {i: 0.0 for i in inst}
        for o in ORD:
            for i in inst:
                for n, j in enumerate(o):
                    k = (i, j); tau = stop_time(pol, s, k, lg)
                    if a == "blind": acc = True
                    elif a == "verifier": acc = lg[k][tau] > TH[f"{pol}|{s}|verifier"]["thr"]
                    else: acc = rbm(pol, "fresh", k, tau, "prog_last" if a == "robometer_prog" else "succ_last") > TH[f"{pol}|{s}|{a}"]["thr"]
                    if acc or n == 2: break
                d[i] += hold[k][SN[s]]["success_after_hold"] / 6
        per[nm] = d
    P(f"\n## [{pol}] fresh, success after hold (%), order-averaged; columns: " + " | ".join(per) + " | Δ StayDone−Clock+Rbm | Δ Clock+StayDone−Clock+Rbm")
    def row(lbl, I):
        v = {nm: 100 * np.mean([per[nm][i] for i in I]) for nm in per}
        P(f"  {lbl:28s} n={len(I):3d}: " + " | ".join(f"{v[nm]:6.2f}" for nm in per) + f" | {v['StayDone stop+accept']-v['Clock+Robometer']:+6.2f} | {v['Clock+StayDone accept']-v['Clock+Robometer']:+6.2f}")
    for b in range(10): row(f"task {b}", [i for i in inst if BASE[i] == b])
    row("ALL", inst); row("excluding tasks 5 and 6", [i for i in inst if BASE[i] not in (5, 6)])
    for split in ("heldout",):
        T = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, split)}
        for lbl, keep in (("all", lambda k: True), ("excl. tasks 5,6", lambda k: BASE[k[0]] not in (5, 6))):
            ks = [k for k in T if keep(k)]; reach = np.mean([T[k][:520].any() for k in ks]); at = np.mean([T[k][519] for k in ks])
            ks1 = [k for k in ks if k[1] == 0]; r1 = np.mean([T[k][:520].any() for k in ks1]); a1 = np.mean([T[k][519] for k in ks1])
            P(f"  held-out reached-vs-successful at 520 ({lbl}): all attempts n={len(ks)} reached {100*reach:.1f} successful {100*at:.1f} gap {100*(reach-at):.1f} | attempt 1 n={len(ks1)} gap {100*(r1-a1):.1f}")
(V / "crossfit2" / "jl_conc.txt").write_text("\n".join(out))
