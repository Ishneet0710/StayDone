"""(b) Evaluate alt-input heads (crossfit_alt.py) on fresh 350x3 vs the StayDone (DINOv2 dense) head:
  - acceptor with the per-task clock stopper (own threshold fit with the grid objective), and full own-stop + own-accept;
  - order-averaged success at the stop check and after the 100-step hold; Delta vs the matching StayDone controller (paired bootstrap);
  - attempt-1 STOP vs fixed 520 (stop & hold); late-check AUROC on fresh checks t in [400,520) vs success-now, with time-only."""
import json, sys, itertools
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from crossfit2 import first_fire, CHECKS
from train_head import auroc
ORD = list(itertools.permutations(range(3)))
HD = Q / "data/checks/fresh_hold"; HC = Q / "data/checks/fresh_hold_custom"
L3 = json.loads((V / "crossfit2" / "locked_v3.json").read_text()); TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text())


def hold_lookup(pol, key, s):
    t, k = key; h = json.load(open(HD / pol / (f"{t}.json" if k == 0 else f"{t}_t{k}.json")))
    for n in ("staydone", "pertask_T", "fixed520"):
        if h[n]["stop"] == s: return h[n]["success_after_hold"]
    for d in HC.iterdir():
        f = d / pol / f"{t}_t{k}.json"
        if f.exists():
            r = json.load(open(f))
            if r["stop"] == s: return r["success_after_hold"]
    return None


def stop_of(lg, rule):
    if rule["k"] == 0: return 520
    sc = np.array([lg[str(t)] for t in CHECKS]); j = int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0])
    return CHECKS[j] if j < len(CHECKS) else 520


def controller(lg, tau, thr, tr, pol, inst):
    rec, per = [], {}
    for o in ORD:
        for i in inst:
            st = 0
            for n, j in enumerate(o):
                k = (i, j); st += tau[k]
                if lg[k][str(tau[k])] > thr or n == 2: break
            ys = bool(tr[k][tau[k] - 1]); yh = hold_lookup(pol, k, tau[k])
            rec.append((ys, yh, n + 1, st)); p = per.setdefault(i, [0, 0]); p[0] += ys / 6; p[1] += (yh if yh is not None else np.nan) / 6
    return rec, per


def main():
    inputs = sys.argv[1:]; out = []; P = lambda s: (print(s, flush=True), out.append(s))
    for pol in ("fastwam", "pi05"):
        tr = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        inst = sorted({t for (t, k) in tr if all((t, j) in tr for j in range(3))})
        perT = {int(b): int(T) for b, T in L3["addendum"]["pertask_fixed_T"][pol].items()}
        sd = {k: {str(t): v for t, v in d.items()} for k, d in
              ((tuple(map(int, k.split("_"))), d) for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items())}
        heads = {"StayDone (DINOv2)": (sd, L3[pol]["rule"], TH[f"{pol}|pertaskT|verifier"]["thr"], TH[f"{pol}|verifier|verifier"]["thr"])}
        for inp in inputs:
            lk = json.loads((V / "crossfit_alt" / f"{inp}_locked.json").read_text())[pol]
            lg = {tuple(map(int, k.split("_"))): d for k, d in json.loads((V / "crossfit_alt" / f"{inp}_fresh_logits_{pol}.json").read_text()).items()}
            heads[inp] = (lg, lk["rule"], lk["acc_thr_clock"], lk["acc_thr_own"])
        P(f"\n## [{pol}] fresh {len(inst)}x3 (order-averaged); attempt-1 STOP vs fixed 520; late AUROC on checks t in [400,520)")
        base = {}
        for name, (lg, rule, thr_c, thr_o) in heads.items():
            tau_c = {k: perT[BASE[k[0]]] for k in tr}; tau_o = {k: stop_of(lg[k], rule) for k in tr}
            rc, pc = controller(lg, tau_c, thr_c, tr, pol, inst); ro, po = controller(lg, tau_o, thr_o, tr, pol, inst)
            if name.startswith("StayDone"): base = dict(c=pc, o=po)
            def summ(rec):
                ys = np.mean([r[0] for r in rec]); hs = [r[1] for r in rec if r[1] is not None]
                return 100 * ys, (100 * np.mean(hs) if len(hs) == len(rec) else float("nan")), np.mean([r[2] for r in rec]), np.mean([r[3] for r in rec]), len(rec) - len(hs)
            def dl(pa, pb, w):
                v = np.array([pa[i][w] - pb[i][w] for i in inst]); rng = np.random.default_rng(0)
                if np.isnan(v).any(): return "n/a"
                b = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(2000)]
                return f"{100*v.mean():+.2f} [{100*np.percentile(b,2.5):+.1f},{100*np.percentile(b,97.5):+.1f}]"
            cs, ch, ca, cst, cm = summ(rc); os_, oh, oa, ost, om = summ(ro)
            a1 = [(bool(tr[(i, 0)][tau_o[(i, 0)] - 1]), hold_lookup(pol, (i, 0), tau_o[(i, 0)]), bool(tr[(i, 0)][519]), hold_lookup(pol, (i, 0), 520)) for i in inst]
            a1h = [x for x in a1 if x[1] is not None]
            sc, y, tt = [], [], []
            for k in tr:
                for t in range(400, 520, 10): sc.append(lg[k][str(t)]); y.append(int(tr[k][t - 1])); tt.append(t)
            P(f"  {name:18s} rule k={rule['k']} thr={rule['thr']} | late AUROC {auroc(np.array(sc), np.array(y)):.3f} (time-only {auroc(np.array(tt, float), np.array(y)):.3f})")
            P(f"      attempt-1 STOP: {100*np.mean([x[0] for x in a1]):.2f} vs 520 {100*np.mean([x[2] for x in a1]):.2f} ({100*(np.mean([x[0] for x in a1])-np.mean([x[2] for x in a1])):+.2f}) | after hold "
              + (f"{100*np.mean([x[1] for x in a1h]):.2f} vs {100*np.mean([x[3] for x in a1h]):.2f} ({100*(np.mean([x[1] for x in a1h])-np.mean([x[3] for x in a1h])):+.2f})" if len(a1h) == len(a1) else f"pending ({len(a1h)}/{len(a1)})"))
            P(f"      clock + own accept (thr {thr_c:.3g}): stop {cs:.2f} | hold {ch:.2f} | att {ca:.2f} | steps {cst:.0f} | Δ vs clock+StayDone stop {dl(pc, base['c'], 0)}, hold {dl(pc, base['c'], 1)}")
            P(f"      own stop + own accept (thr {thr_o:.3g}): stop {os_:.2f} | hold {oh:.2f}{' (missing %d holds)' % om if om else ''} | att {oa:.2f} | steps {ost:.0f} | Δ vs StayDone stop+accept stop {dl(po, base['o'], 0)}, hold {dl(po, base['o'], 1)}")
    (V / "crossfit2" / "alt_eval.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
