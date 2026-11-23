"""Jiafei-level review, analysis 3: evaluate text-readout, pooled, leave-one-policy-out (LOPO) and label-budget heads on fresh 350x3
after the hold: clock + own accept, and own stop + own accept (stop and after hold; missing hold replays are listed for
hold_custom.py with --stops-only).  usage: python jl_eval.py [--stops-only]"""
import json, sys, itertools
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from alt_eval import controller, hold_lookup, stop_of
from grid import logit_table
ORD = list(itertools.permutations(range(3)))
L3 = json.loads((V / "crossfit2" / "locked_v3.json").read_text()); TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text())
CH = V / "cpu_heads"


def heads(pol):
    H = {}
    sd = {tuple(map(int, k.split("_"))): {str(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
    H["StayDone (task-ID readout, own policy)"] = (sd, L3[pol]["rule"], TH[f"{pol}|pertaskT|verifier"]["thr"], TH[f"{pol}|verifier|verifier"]["thr"], True)
    other = "pi05" if pol == "fastwam" else "fastwam"
    lgx, _ = logit_table(other, pol, "fresh")
    H[f"LOPO: trained on {other} only (its rule + thresholds)"] = ({k: {str(t): v for t, v in d.items()} for k, d in lgx.items()}, L3[other]["rule"],
                                                                 TH[f"{other}|pertaskT|verifier"]["thr"], TH[f"{other}|verifier|verifier"]["thr"], True)
    for tag, f, full in (("instruction-text readout", f"text_{pol}_locked.json", True), ("pooled over both policies", "pooled_locked.json", True)) + tuple(
            (f"budget {n} instances ({3*n} rollouts)", f"budget_{n}_{pol}_locked.json", False) for n in (17, 34, 90, 179)):
        fl = CH / f; lf = CH / f"{f.split('_locked')[0].replace('_' + pol, '')}_fresh_logits_{pol}.json"
        if not fl.exists() or not lf.exists(): H[tag] = None; continue
        lk = json.loads(fl.read_text())[pol]
        H[tag] = ({tuple(map(int, k.split("_"))): d for k, d in json.loads(lf.read_text()).items()}, lk["rule"], lk["acc_thr_clock"], lk["acc_thr_own"], full)
    return H


def main():
    stops_only = "--stops-only" in sys.argv; out = []; P = lambda s: (print(s, flush=True), out.append(s))
    for pol in ("fastwam", "pi05"):
        tr = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        inst = sorted({t for (t, k) in tr if all((t, j) in tr for j in range(3))})
        perT = {int(b): int(T) for b, T in L3["addendum"]["pertask_fixed_T"][pol].items()}
        P(f"\n## [{pol}] fresh 350x3, order-averaged; success after the 100-step hold (at the stop check)")
        need = {}
        for name, h in heads(pol).items():
            if h is None: P(f"  {name}: not available"); continue
            lg, rule, thr_c, thr_o, full = h
            tau_c = {k: perT[BASE[k[0]]] for k in tr}; rc, _ = controller(lg, tau_c, thr_c, tr, pol, inst)
            line = f"  {name:52s} clock + accept: {100*np.mean([r[1] for r in rc]):.2f} ({100*np.mean([r[0] for r in rc]):.2f}), att {np.mean([r[2] for r in rc]):.2f}"
            if full:
                tau_o = {k: stop_of(lg[k], rule) for k in tr}
                for k, s in tau_o.items():
                    if hold_lookup(pol, k, s) is None: need[f"{k[0]}_{k[1]}"] = s
                if not stops_only:
                    ro, _ = controller(lg, tau_o, thr_o, tr, pol, inst); hs = [r[1] for r in ro]
                    a1 = [(bool(tr[(i, 0)][tau_o[(i, 0)] - 1]), hold_lookup(pol, (i, 0), tau_o[(i, 0)]), hold_lookup(pol, (i, 0), 520)) for i in inst]
                    line += (f" | stop + accept: {100*np.mean(hs):.2f} ({100*np.mean([r[0] for r in ro]):.2f}), att {np.mean([r[2] for r in ro]):.2f}" if None not in hs else " | stop + accept: holds pending")
                    if all(x[1] is not None for x in a1):
                        line += f" | attempt-1 STOP after hold vs 520: {100*(np.mean([x[1] for x in a1]) - np.mean([x[2] for x in a1])):+.2f}"
            P(line)
        if need:
            json.dump(need, open(V / f"jl_stops_{pol}.json", "w")); P(f"  hold replays needed: {len(need)} -> verifier/jl_stops_{pol}.json")
    if not stops_only: (V / "crossfit2" / "jl_eval.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
