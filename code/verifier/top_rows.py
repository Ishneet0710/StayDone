"""Pre-declared TOPReward-32B rows on the fresh test set (verifier/topreward_prefix/<run>/task<t>_trial<k>_c<cut>.json; prefix to the stop).
Acceptor thresholds fit on TRAINING triples exactly as for Robometer (grid objective: max order-averaged success, ties fewer attempts,
401 quantile candidates + never-accept; StayDone stopper uses OOF stop times on training). Readout (s_top vs yn) chosen per policy and
stopper by training success only. Label-matched logistic variant on [s_top, yn, t/520, task one-hot], 5-fold cross-fitted, deployed =
mean of fold models, same threshold objective. Evaluated on fresh 350x3, order-averaged, success after the 100-step hold (at stop)."""
import json, sys, itertools
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from grid import logit_table, stop_time, rbm
from label_matched import LogisticRegression, FOLDS
ORD = list(itertools.permutations(range(3)))
TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text()); HD = Q / "data/checks/fresh_hold"; TP = V / "topreward_prefix"
SN = {"verifier": "staydone", "pertaskT": "pertask_T", "fixed520": "fixed520"}


def tp(pol, split, key, cut, comp):
    f = TP / RUNS[(pol, split)] / f"task{key[0]}_trial{key[1]}_c{cut}.json"
    return json.loads(f.read_text())["comps"][comp] if f.exists() else None


def run(A, tau, inst, Y=None):
    rec = []
    for o in ORD:
        for i in inst:
            st = 0
            for n, j in enumerate(o):
                k = (i, j); st += tau[k]
                if A[k] or n == 2: break
            rec.append((i, k, n + 1, st))
    return rec


def pick(S, Y, tau, inst):
    vals = np.unique(np.quantile([S[(i, j)] for i in inst for j in range(3)], np.linspace(0, 1, 401)))
    best = None
    for thr in np.concatenate([[np.inf], vals[::-1]]):
        rec = run({k: v > thr for k, v in S.items()}, tau, inst)
        c = (round(np.mean([Y[k] for _, k, _, _ in rec]), 12), -np.mean([a for _, _, a, _ in rec]))
        if best is None or c > best: best, bt, bs = c, thr, c[0]
    return float(bt), bs


def main():
    out = []; P = lambda s: (print(s, flush=True), out.append(s))
    for pol in ("fastwam", "pi05"):
        lgt, trt = logit_table(pol, pol, "train")
        lgf = {tuple(map(int, k.split("_"))): {int(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
        trf = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        hold = {k: json.loads((HD / pol / (f"{k[0]}.json" if k[1] == 0 else f"{k[0]}_t{k[1]}.json")).read_text()) for k in trf}
        inst_f = sorted({t for (t, k) in trf if all((t, j) in trf for j in range(3))}); N = 6 * len(inst_f)
        P(f"\n## [{pol}] fresh {len(inst_f)}x3; cell = success after hold (at stop) | attempts | steps excl. hold | train-fit choice")
        res = {}
        for s in ("pertaskT", "verifier", "fixed520"):
            taut = {k: stop_time(pol, s, k, lgt) for k in trt}; tauf = {k: stop_time(pol, s, k, lgf) for k in trf}
            Yt = {k: bool(trt[k][taut[k] - 1]) for k in trt}
            Ys = {k: bool(trf[k][tauf[k] - 1]) for k in trf}; Yh = {k: bool(hold[k][SN[s]]["success_after_hold"]) for k in trf}
            inst_t = sorted({i for (i, j) in trt if all((i, jj) in trt and tp(pol, "train", (i, jj), taut[(i, jj)], "s_top") is not None for jj in range(3))})
            cand = {}
            for comp in ("s_top", "yn"):
                St = {k: tp(pol, "train", k, taut[k], comp) for k in trt if k[0] in set(inst_t)}
                thr, ts = pick(St, Yt, taut, inst_t); cand[comp] = (thr, ts)
            comp = max(cand, key=lambda c: cand[c][1]); thr = cand[comp][0]
            Af = {k: tp(pol, "fresh", k, tauf[k], comp) > thr for k in trf}
            # label-matched logistic
            def feat(split, k, tau_): return [tp(pol, split, k, tau_, "s_top"), tp(pol, split, k, tau_, "yn"), tau_ / 520.0] + list(np.eye(10)[BASE[k[0]]])
            ks = [k for k in trt if k[0] in set(inst_t)]; X = np.array([feat("train", k, taut[k]) for k in ks]); y = np.array([Yt[k] for k in ks], float)
            mu, sd = X[:, :3].mean(0), X[:, :3].std(0) + 1e-6; nrm = lambda A_: np.concatenate([(A_[:, :3] - mu) / sd, A_[:, 3:]], 1)
            kf = sorted(trf); XF = np.array([feat("fresh", k, tauf[k]) for k in kf]); oof = np.zeros(len(ks)); dep = np.zeros(len(kf))
            for f in range(5):
                m_ = np.array([FOLDS[str(k[0])] != f for k in ks])
                lr = LogisticRegression(C=1.0, max_iter=500).fit(nrm(X[m_]), y[m_]); oof[~m_] = lr.decision_function(nrm(X[~m_])); dep += lr.decision_function(nrm(XF)) / 5
            thr_lm, ts_lm = pick(dict(zip(ks, oof)), Yt, taut, inst_t)
            Alm = {k: v > thr_lm for k, v in zip(kf, dep)}
            Asd = {k: lgf[k][tauf[k]] > TH[f"{pol}|{s}|verifier"]["thr"] for k in trf}
            Arb = {c: {k: rbm(pol, "fresh", k, tauf[k], "succ_last" if c == "robometer_succ" else "prog_last") > TH[f"{pol}|{s}|{c}"]["thr"] for k in trf} for c in ("robometer_succ", "robometer_prog")}
            for nm, A in ((f"TOPReward ({comp}; train succ s_top {100*cand['s_top'][1]:.1f} / yn {100*cand['yn'][1]:.1f})", Af), ("label-matched TOPReward", Alm),
                          ("Robometer succ", Arb["robometer_succ"]), ("Robometer prog", Arb["robometer_prog"]), ("StayDone accept", Asd)):
                rec = run(A, tauf, inst_f); ch = sum(Yh[k] for _, k, _, _ in rec); cs = sum(Ys[k] for _, k, _, _ in rec)
                per = {}
                for i, k, _, _ in rec: per[i] = per.get(i, 0) + Yh[k] / 6
                res[(s, nm.split(" (")[0] if nm.startswith("TOPReward") else nm)] = dict(ch=ch, per=per)
                P(f"  [{s:8s}] {nm:58s}: {100*ch/N:.2f} ({100*cs/N:.2f}) | {np.mean([r[2] for r in rec]):.2f} | {np.mean([r[3] for r in rec]):.0f}")
        # strongest timer + reward judge vs StayDone stop+accept
        judges = {k: v for k, v in res.items() if k[0] == "pertaskT" and k[1] != "StayDone accept"}
        best = max(judges, key=lambda k: judges[k]["ch"]); sd = res[("verifier", "StayDone accept")]
        v = np.array([sd["per"][i] - judges[best]["per"][i] for i in inst_f]); rng = np.random.default_rng(0)
        bs = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(2000)]
        P(f"  FULL CONTROLLER: StayDone stop+accept {100*sd['ch']/N:.2f} vs strongest timer + reward judge [{best[1]}] {100*judges[best]['ch']/N:.2f}: "
          f"Δ {100*(sd['ch']-judges[best]['ch'])/N:+.2f} (exact {sd['ch']-judges[best]['ch']}/{N}) [paired instance CI {100*np.percentile(bs,2.5):+.2f},{100*np.percentile(bs,97.5):+.2f}]")
    (V / "crossfit2" / "top_rows.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
