"""(a) After-hold STOPPER x ACCEPTOR grid on fresh 350x3 (pre-declared 23 Nov ~15:50 UTC). Locked thresholds (grid_thresholds.json) for
blind / Robometer succ / Robometer prog / StayDone; label-matched Robometer acceptor fitted exactly as label_matched.py (per stopper,
same features/labels/folds/objective). Every accepted (or forced final) attempt scored at the stop check and after the 100-step hold
(data/checks/fresh_hold). Plus attempt-1 STOP after hold, cadence-oracle early exit after hold (data/checks/fresh_hold_custom/oracle +
reused replays), oracle any-of-3 after hold (fixed-520 holds)."""
import json, sys, itertools
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from grid import logit_table, stop_time, rbm
from label_matched import feats, pick, LogisticRegression, run, FOLDS
ORD = list(itertools.permutations(range(3)))
TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text())
HD = Q / "data/checks/fresh_hold"; HC = Q / "data/checks/fresh_hold_custom/oracle"
SNAME = {"verifier": "staydone", "pertaskT": "pertask_T", "fixed520": "fixed520"}


def lm_acceptor(pol, s, lgt, trt, lgf, trf):
    taut = {k: stop_time(pol, s, k, lgt) for k in trt}; tauf = {k: stop_time(pol, s, k, lgf) for k in trf}
    Yt = {k: bool(trt[k][taut[k] - 1]) for k in trt}
    Xt = {k: feats(pol, "train", k, taut[k], lgt, False) for k in trt}; Xt = {k: v for k, v in Xt.items() if v is not None}
    Xf = {k: feats(pol, "fresh", k, tauf[k], lgf, False) for k in trf}
    ks = sorted(Xt); X = np.array([Xt[k] for k in ks]); y = np.array([Yt[k] for k in ks], float)
    mu, sd = X[:, :3].mean(0), X[:, :3].std(0) + 1e-6; norm = lambda A: np.concatenate([(A[:, :3] - mu) / sd, A[:, 3:]], 1)
    oof = np.zeros(len(ks)); kf = sorted(Xf); XF = np.array([Xf[k] for k in kf]); dep = np.zeros(len(kf))
    for f in range(5):
        m_ = np.array([FOLDS[str(k[0])] != f for k in ks])
        lr = LogisticRegression(C=1.0, max_iter=500).fit(norm(X[m_]), y[m_]); oof[~m_] = lr.decision_function(norm(X[~m_])); dep += lr.decision_function(norm(XF)) / 5
    So = dict(zip(ks, oof)); inst_t = sorted({i for (i, j) in So if all((i, jj) in So for jj in range(3))})
    thr = pick(So, Yt, taut, inst_t); return {k: v > thr for k, v in zip(kf, dep)}, thr


def main():
    out = []; P = lambda s: (print(s, flush=True), out.append(s))
    for pol in ("fastwam", "pi05"):
        lgt, trt = logit_table(pol, pol, "train")
        lgf = {tuple(map(int, k.split("_"))): {int(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
        trf = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        hold = {k: json.loads((HD / pol / (f"{k[0]}.json" if k[1] == 0 else f"{k[0]}_t{k[1]}.json")).read_text()) for k in trf}
        inst = sorted({t for (t, k) in trf if all((t, j) in hold for j in range(3))}); N = 6 * len(inst)
        one_s = sum(trf[(i, j)][519] for i in inst for j in range(3)) * 2; one_h = sum(hold[(i, j)]["fixed520"]["success_after_hold"] for i in inst for j in range(3)) * 2
        P(f"\n## [{pol}] after-hold grid, fresh {len(inst)}x3, order-averaged (/{N}); one attempt to 520: at stop {100*one_s/N:.2f}, after hold {100*one_h/N:.2f}")
        P(f"  cell = after hold % (at stop %) | Δ vs one attempt after hold | attempts | steps excl. hold")
        for s in ("fixed520", "pertaskT", "verifier"):
            tauf = {k: stop_time(pol, s, k, lgf) for k in trf}
            for k in trf: assert hold[k][SNAME[s]]["stop"] == tauf[k]
            Ys = {k: bool(trf[k][tauf[k] - 1]) for k in trf}; Yh = {k: bool(hold[k][SNAME[s]]["success_after_hold"]) for k in trf}
            row = []
            for a in ("blind", "robometer_succ", "robometer_prog", "label-matched", "verifier"):
                if a == "blind": A = {k: True for k in trf}
                elif a == "label-matched": A, _ = lm_acceptor(pol, s, lgt, trt, lgf, trf)
                elif a == "verifier": A = {k: lgf[k][tauf[k]] > TH[f"{pol}|{s}|verifier"]["thr"] for k in trf}
                else: A = {k: rbm(pol, "fresh", k, tauf[k], "succ_last" if a == "robometer_succ" else "prog_last") > TH[f"{pol}|{s}|{a}"]["thr"] for k in trf}
                rec = run(A, Ys, tauf, inst)
                cs = sum(Ys[k] for _, k, _, _ in rec); ch = sum(Yh[k] for _, k, _, _ in rec)
                row.append(f"{a}: {100*ch/N:.2f} ({100*cs/N:.2f}) | {100*(ch-one_h)/N:+.2f} | {np.mean([x[2] for x in rec]):.2f} | {np.mean([x[3] for x in rec]):.0f}")
            P(f"  [{s}] " + "  ||  ".join(row))
        # attempt-1 STOP after hold
        a1 = [i for i in inst]
        P("  attempt-1 STOP (n=%d): " % len(a1) + ", ".join(f"{s} at stop {100*np.mean([trf[(i,0)][hold[(i,0)][SNAME[s]]['stop']-1] for i in a1]):.2f} -> after hold {100*np.mean([hold[(i,0)][SNAME[s]]['success_after_hold'] for i in a1]):.2f}" for s in ("fixed520", "pertaskT", "verifier")))
        # oracles
        orc = {}
        for k in trf:
            t = next((c for c in range(10, 521, 10) if trf[k][c - 1]), 520)
            hit = next((hold[k][s] for s in ("staydone", "pertask_T", "fixed520") if hold[k][s]["stop"] == t), None)
            if hit is None:
                f = HC / pol / f"{k[0]}_t{k[1]}.json"
                hit = json.loads(f.read_text()) if f.exists() else None
            orc[k] = (bool(trf[k][t - 1]), None if hit is None else bool(hit["success_after_hold"]))
        have = [k for k in orc if orc[k][1] is not None]
        if len(have) == len(orc):
            P(f"  oracle early exit (C=10, fallback 520): attempt 1 at stop {100*np.mean([orc[(i,0)][0] for i in inst]):.2f} -> after hold {100*np.mean([orc[(i,0)][1] for i in inst]):.2f}; "
              f"all attempts at stop {100*np.mean([orc[k][0] for k in trf]):.2f} -> after hold {100*np.mean([orc[k][1] for k in trf]):.2f}")
        else:
            P(f"  oracle early exit after hold: PENDING ({len(have)}/{len(orc)} replays)")
        P(f"  oracle any-of-3 at 520: at stop {100*np.mean([max(trf[(i,j)][519] for j in range(3)) for i in inst]):.2f} -> after hold {100*np.mean([max(hold[(i,j)]['fixed520']['success_after_hold'] for j in range(3)) for i in inst]):.2f}")
    (V / "crossfit2" / "after_hold_grid.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
