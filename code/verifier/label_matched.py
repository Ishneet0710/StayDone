"""Label-matched reward acceptor on the fresh set (pre-declared 23 Nov ~14:45 UTC).
For each policy and stopper s in {clock = per-task T, StayDone}: logistic acceptor over cached zero-shot features at the decision frame
tau_s (Robometer succ_last + prog_last on the prefix to tau, tau/520, base-task one-hot) [+ variant with the StayDone logit at tau],
label = success flag after step tau (the same continued-rollout labels the StayDone ACCEPT threshold is fit on). TOPReward is not
scored on the fresh rollouts -> not used. Cross-fitted with the same 5 instance folds (OOF decision values on training); deployed =
mean of the 5 fold models. Threshold = same training-only objective as the grid (max order-averaged retry success on the 353 training
triples, ties -> fewer attempts, 401 quantile candidates + never-accept). Evaluate on fresh 350x3, order-averaged, at the stop check and
after the 100-step hold (data/checks/fresh_hold); paired instance bootstrap (2,000); accept precision / false-accept rate; task-clustered
bootstrap (resample base tasks, 2,000) of the headline after-hold Delta (StayDone stop+accept vs clock+Robometer)."""
import json, sys, itertools
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from grid import logit_table, stop_time, rbm
from crossfit2 import valid_trace


class LogisticRegression:
    """L2-regularised logistic regression (C = inverse strength), LBFGS (same as retry_logit.py)"""
    def __init__(self, C=1.0, max_iter=500): self.C, self.it = C, max_iter
    def fit(self, X, y):
        X = torch.tensor(X, dtype=torch.float64); y = torch.tensor(y, dtype=torch.float64)
        w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=self.it, line_search_fn="strong_wolfe")
        def clo():
            opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y, reduction="sum") + 0.5 / self.C * (w * w).sum(); l.backward(); return l
        opt.step(clo); self.w, self.b = w.detach(), b.detach(); return self
    def decision_function(self, X): return (torch.tensor(X, dtype=torch.float64) @ self.w + self.b).numpy()
ORD = list(itertools.permutations(range(3)))
TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text()); FOLDS = json.loads((V / "crossfit" / "folds.json").read_text())
HD = Q / "data/checks/fresh_hold"; SNAME = {"verifier": "staydone", "pertaskT": "pertask_T"}
RBM = {"fastwam": "robometer_prog", "pi05": "robometer_succ"}


def feats(pol, split, key, tau, lg, with_v):
    s, p = rbm(pol, split, key, tau, "succ_last"), rbm(pol, split, key, tau, "prog_last")
    if s is None or p is None: return None
    f = [s, p, tau / 520.0] + list(np.eye(10)[BASE[key[0]]])
    return f + ([lg[key][tau]] if with_v else [])


def run(A, Y, tau, inst):
    """order-averaged: returns per (order,instance) list of (accepted key) and attempts, steps"""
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
        rec = run({k: v > thr for k, v in S.items()}, Y, tau, inst)
        c = (round(np.mean([Y[k] for _, k, _, _ in rec]), 12), -np.mean([a for _, _, a, _ in rec]))
        if best is None or c > best: best, bt = c, thr
    return bt


def main():
    out = []; P = lambda s: (print(s, flush=True), out.append(s))
    P("TOPReward on the fresh test rollouts: NOT scored (no reward_scores under fastwam_fresh_test / pi05_fresh_test) -> excluded.")
    for pol in ("fastwam", "pi05"):
        lgt, trt = logit_table(pol, pol, "train")                      # OOF StayDone logits on training
        lgf = {tuple(map(int, k.split("_"))): {int(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
        trf = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        hold = {}
        for (t, k) in trf:
            hold[(t, k)] = json.loads((HD / pol / (f"{t}.json" if k == 0 else f"{t}_t{k}.json")).read_text())
        inst_f = sorted({t for (t, k) in trf if all((t, j) in hold for j in range(3))})
        P(f"\n## [{pol}] fresh {len(inst_f)} x 3")
        res = {}
        for s in ("pertaskT", "verifier"):
            taut = {k: stop_time(pol, s, k, lgt) for k in trt}; tauf = {k: stop_time(pol, s, k, lgf) for k in trf}
            Yt = {k: bool(trt[k][taut[k] - 1]) for k in trt}
            Ys = {k: bool(trf[k][tauf[k] - 1]) for k in trf}; Yh = {k: bool(hold[k][SNAME[s]]["success_after_hold"]) for k in trf}
            for k in trf: assert hold[k][SNAME[s]]["stop"] == tauf[k]
            for name, wv in (("LM-Robometer", False), ("LM-Robometer+StayDone-logit", True)):
                Xt = {k: feats(pol, "train", k, taut[k], lgt, wv) for k in trt}; Xt = {k: v for k, v in Xt.items() if v is not None}
                Xf = {k: feats(pol, "fresh", k, tauf[k], lgf, wv) for k in trf}
                ks = sorted(Xt); X = np.array([Xt[k] for k in ks]); y = np.array([Yt[k] for k in ks], float)
                nc = 3 if not wv else 4; mu, sd = X[:, :nc].mean(0), X[:, :nc].std(0) + 1e-6
                norm = lambda A: np.concatenate([(A[:, :nc] - mu) / sd, A[:, nc:]], 1)
                oof = np.zeros(len(ks)); kf = sorted(Xf); XF = np.array([Xf[k] for k in kf]); dep = np.zeros(len(kf))
                for f in range(5):
                    m_ = np.array([FOLDS[str(k[0])] != f for k in ks])
                    lr = LogisticRegression(C=1.0, max_iter=500).fit(norm(X[m_]), y[m_])
                    oof[~m_] = lr.decision_function(norm(X[~m_])); dep += lr.decision_function(norm(XF)) / 5
                So = dict(zip(ks, oof)); Sf = dict(zip(kf, dep))
                inst_t = sorted({i for (i, j) in So if all((i, jj) in So for jj in range(3))})
                thr = pick(So, Yt, taut, inst_t)
                res[(s, name)] = dict(A={k: Sf[k] > thr for k in kf}, thr=thr)
            # locked acceptors for comparison
            res[(s, "StayDone")] = dict(A={k: lgf[k][tauf[k]] > TH[f"{pol}|{s}|verifier"]["thr"] for k in trf}, thr=TH[f"{pol}|{s}|verifier"]["thr"])
            R = {k: rbm(pol, "fresh", k, tauf[k], "prog_last" if RBM[pol] == "robometer_prog" else "succ_last") for k in trf}
            res[(s, "zero-shot Robometer")] = dict(A={k: R[k] > TH[f"{pol}|{s}|{RBM[pol]}"]["thr"] for k in trf}, thr=TH[f"{pol}|{s}|{RBM[pol]}"]["thr"])
            for a in ("StayDone", "zero-shot Robometer", "LM-Robometer", "LM-Robometer+StayDone-logit"):
                r = res[(s, a)]; rec = run(r["A"], Ys, tauf, inst_f)
                r.update(rec=rec, Ys=Ys, Yh=Yh, att=np.mean([x[2] for x in rec]), steps=np.mean([x[3] for x in rec]),
                         cs=sum(Ys[k] for _, k, _, _ in rec), ch=sum(Yh[k] for _, k, _, _ in rec))
                acc = [k for k in trf if r["A"][k]]; fail_s = [k for k in trf if not Ys[k]]; fail_h = [k for k in trf if not Yh[k]]
                r["prec_s"] = np.mean([Ys[k] for k in acc]) if acc else float("nan"); r["far_s"] = np.mean([r["A"][k] for k in fail_s])
                r["prec_h"] = np.mean([Yh[k] for k in acc]) if acc else float("nan"); r["far_h"] = np.mean([r["A"][k] for k in fail_h])
                r["n_acc"] = len(acc)
        N = 6 * len(inst_f)
        def per(r, which):
            d = {}
            for i, k, _, _ in r["rec"]: d[i] = d.get(i, 0) + float(r["Ys" if which == "s" else "Yh"][k]) / 6
            return d
        def boot(da, db):
            v = np.array([da[i] - db[i] for i in inst_f]); rng = np.random.default_rng(0)
            b = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(2000)]
            return 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
        refs = {"clock+StayDone": res[("pertaskT", "StayDone")], "StayDone+StayDone": res[("verifier", "StayDone")]}
        for s in ("pertaskT", "verifier"):
            for a in ("StayDone", "zero-shot Robometer", "LM-Robometer", "LM-Robometer+StayDone-logit"):
                r = res[(s, a)]; sn = "clock" if s == "pertaskT" else "StayDone stop"
                cells = []
                for rn, rr in refs.items():
                    for w in ("s", "h"):
                        lo, hi = boot(per(r, w), per(rr, w)); dv = 100 * ((r["cs"] if w == "s" else r["ch"]) - (rr["cs"] if w == "s" else rr["ch"])) / N
                        cells.append(f"vs {rn} {'stop' if w=='s' else 'hold'} {dv:+.2f} [{lo:+.1f},{hi:+.1f}]")
                P(f"  {sn:13s} + {a:28s}: at stop {r['cs']}/{N}={100*r['cs']/N:.2f} | after hold {r['ch']}/{N}={100*r['ch']/N:.2f} | att {r['att']:.2f} | steps {r['steps']:.0f} excl. hold | "
                  f"accept precision {r['prec_s']:.3f} (hold {r['prec_h']:.3f}), false-accept {r['far_s']:.3f} (hold {r['far_h']:.3f}), n accepted {r['n_acc']}/1050 | thr {r['thr']:.4g}")
                P("      " + " | ".join(cells))
        # task-clustered bootstrap of the headline after-hold Delta (StayDone stop+accept vs clock + zero-shot Robometer)
        a, b = per(res[("verifier", "StayDone")], "h"), per(res[("pertaskT", "zero-shot Robometer")], "h")
        byb = {}
        for i in inst_f: byb.setdefault(BASE[i], []).append(a[i] - b[i])
        tasks = sorted(byb); rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            pick_ = rng.integers(len(tasks), size=len(tasks)); v = np.concatenate([byb[tasks[t]] for t in pick_]); bs.append(v.mean())
        dv = np.mean([a[i] - b[i] for i in inst_f])
        P(f"  HEADLINE after-hold Δ (StayDone stop+accept − clock+{RBM[pol][10:]} zero-shot): {100*dv:+.3f}; task-clustered bootstrap (10 base tasks, 2,000) "
          f"[{100*np.percentile(bs,2.5):+.2f}, {100*np.percentile(bs,97.5):+.2f}]; per-task Δ: " + ", ".join(f"{t}:{100*np.mean(byb[t]):+.1f}(n={len(byb[t])})" for t in tasks))
    (V / "crossfit2" / "label_matched.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
