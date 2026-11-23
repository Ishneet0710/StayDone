"""Lead item (c): a logistic 'stacked off-the-shelf rewards' head for RETRY (FastWAM, where TOPReward exists on both sides):
features = [TOPReward s_top, TOPReward yn, Robometer prog_last, Robometer succ_last, t (=700 for every final frame, constant),
base-task one-hot]; label = success_at_end of the attempt (same endpoint label the verifier RETRY score is judged on).
Cross-fitted with the same 5 instance folds (OOF logits for threshold selection), deployed = mean of the 5 fold models on held-out;
threshold selection + order-averaged retry exactly as retry_matched.py."""
import json, sys
import numpy as np
import torch
class LogisticRegression:
    """L2-regularised logistic regression (C = inverse strength, as sklearn), fit with LBFGS"""
    def __init__(self, C=1.0, max_iter=2000): self.C, self.it = C, max_iter
    def fit(self, X, y):
        X = torch.tensor(X, dtype=torch.float64); y = torch.tensor(y, dtype=torch.float64)
        w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=self.it, line_search_fn="strong_wolfe")
        def clo():
            opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y, reduction="sum") + 0.5 / self.C * (w * w).sum(); l.backward(); return l
        opt.step(clo); self.w, self.b = w.detach(), b.detach(); return self
    def decision_function(self, X): return (torch.tensor(X, dtype=torch.float64) @ self.w + self.b).numpy()
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from retry_matched import ext, triples, run_retry, pick, boot
FOLDS = json.loads((V / "crossfit" / "folds.json").read_text())
pol = "fastwam"
keys = [("topreward_32b", "s_top"), ("topreward_32b", "yn"), ("robometer_4b", "prog_last"), ("robometer_4b", "succ_last")]
Ytr, Yh = triples(pol, "train"), triples(pol, "heldout")
def mat(split, Y):
    cols = [ext(pol, split, *k) for k in keys]
    ks = sorted(k for k in Y if all(k in c for c in cols))
    X = np.array([[c[k] for c in cols] + [700.0] + list(np.eye(10)[BASE[k[0]]]) for k in ks])
    return ks, X, np.array([Y[k] for k in ks], float)
kt, Xt, yt = mat("train", Ytr); kh, Xh, yh = mat("heldout", Yh)
mu, sd = Xt[:, :5].mean(0), Xt[:, :5].std(0) + 1e-6
norm = lambda X: np.concatenate([(X[:, :5] - mu) / sd, X[:, 5:]], 1)
oof = np.zeros(len(kt)); dep = np.zeros(len(kh))
for f in range(5):
    tr = np.array([FOLDS[str(k[0])] != f for k in kt])
    m = LogisticRegression(C=1.0, max_iter=2000).fit(norm(Xt[tr]), yt[tr])
    oof[~tr] = m.decision_function(norm(Xt[~tr])); dep += m.decision_function(norm(Xh)) / 5
So = dict(zip(kt, oof)); Sh = dict(zip(kh, dep))
ti = sorted({i for (i, k) in So if all((i, j) in So for j in range(3))}); hi = sorted({i for (i, k) in Sh if all((i, j) in Sh for j in range(3))})
thr = pick(So, Ytr, ti); s, a, r, sp, per = run_retry(Sh, Yh, hi, thr); lo, up = boot(per)
first = np.mean([Yh[(i, j)] for i in hi for j in range(3)]); orc = np.mean([max(Yh[(i, j)] for j in range(3)) for i in hi])
from train_head import auroc
print(f"[fastwam] stacked logistic (TOPReward s_top+yn, Robometer prog+succ, t, task one-hot), {len(hi)} held-out inst: OOF final AUROC {auroc(oof, yt.astype(int)):.3f}, "
      f"held-out {auroc(dep, yh.astype(int)):.3f} | RETRY train-tuned {100*s:.1f} ({a:.2f} att, {100*(s-first):+.1f}, {100*(s-first)/(orc-first):.0f}% headroom; "
      f"rescued {r:.1f} spoiled {sp:.1f}) [CI {lo:+.1f},{up:+.1f}] vs first {100*first:.1f}, oracle {100*orc:.1f}")
