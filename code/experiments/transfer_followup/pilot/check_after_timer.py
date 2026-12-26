"""After the timer stops the robot: can a verifier that never saw this family tell a kept goal from a failure?

Exploratory. This question was chosen after reading the round 2 result on the same rollouts, and the 5% cut-off is set on
the scored rollouts themselves. A claim needs fresh resets and a threshold fixed on other families.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import unseen_families as u
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--labels", type=Path, nargs="+", required=True)
parser.add_argument("--scores", type=Path, nargs="+", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
rows = [r for l, s in zip(args.labels, args.scores) for r in u.load(l, s)]
dense = [r for r in rows if r["switch"] is None]
tasks = np.array([r["task"] for r in dense])
fam = np.array([u.FAMILY[t] for t in tasks])
held, judge = np.stack([r["held"] for r in dense]), np.stack([r["judge"] for r in dense])
fams = np.unique(fam)
T = np.array(u.timer_choices(tasks, dense[0]["steps"]))
c = np.zeros(len(dense), int)
for f in fams: c[fam == f] = T[u.earliest_good(T[:, fam != f], held[fam != f], tasks[fam != f])][fam == f]
i = np.arange(len(dense))
y = held[i, c]
print("timer stops: kept", y.sum(), "failed", (~y).sum(), "of", len(y))
report = dict(kept=int(y.sum()), failed=int((~y).sum()), failed_by_task={str(t): int((~y[tasks == t]).sum()) for t in np.unique(tasks)})
todo = [(f, m) for m in ("after_hold", "after_hold_switch") for f in fams]
P = Parallel(n_jobs=8, prefer="threads")(delayed(u.predict)(rows, dense, (f,), m) for f, m in todo)
score = {"judge": judge}
for (f, m), p in zip(todo, P): score.setdefault(m, np.zeros(held.shape))[fam == f] = p[f]
rng = np.random.default_rng(0)
names = np.unique(tasks)
idx = {t: np.flatnonzero(tasks == t) for t in names}
boots = [np.concatenate([idx[t] for t in rng.choice(names, len(names))]) for _ in range(1000)]
for k, s in score.items():
    v = s[i, c]
    b = [roc_auc_score(y[q], v[q]) for q in boots if 0 < y[q].sum() < len(q)]
    fails = np.flatnonzero(~y)
    cut = np.quantile(v[y], .05)
    hard = {str(t): float(roc_auc_score(y[idx[t]], v[idx[t]])) for t in names if 5 <= (~y[idx[t]]).sum() <= len(idx[t]) - 5}
    report[k] = dict(ranks_kept_above_failed=float(roc_auc_score(y, v)), interval_by_task=np.quantile(b, [.025, .975]).tolist(),
                     failures_caught_at_5_percent_false_rejections=float(np.mean(v[fails] < cut)), within_task=hard)
    print(k, json.dumps(report[k]))
args.output.write_text(json.dumps(report, indent=2) + "\n")
