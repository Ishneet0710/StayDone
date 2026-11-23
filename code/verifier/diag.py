"""Diagnostics (NOT results): validation headroom, check-level AUROC vs current success, and the threshold sweep on
held-out attempt 1 (what the best threshold in hindsight would give; used only to tell 'bad score' from 'bad threshold transfer')."""
import sys
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from stop_eval import traces, load_scores, evaluate, oracle_grid, T0
from train_head import auroc

for spec in sys.argv[1:]:
    S = load_scores(spec); print(f"### {spec}")
    for pol in ("fastwam", "pi05"):
        for split in ("train", "heldout"):
            TR = traces(pol, split); Sx = S[RUNS[(pol, split)]]
            ids = sorted(i for i in TR if i in Sx and (split == "train" or i[1] == 0))
            sc, y, pre_sc, pre_y = [], [], [], []
            for i in ids:
                for t in range(10, T0, 10):
                    if t in Sx[i]: sc.append(Sx[i][t]); y.append(TR[i][t - 1])
            sc, y = np.array(sc), np.array(y)
            base = np.mean([TR[i][T0 - 1] for i in ids])
            sweep = {}
            for k in (1, 2):
                for q in np.linspace(0.5, 0.9999, 200):
                    thr = np.quantile(sc, q); sweep[(k, round(q, 4))] = (evaluate(Sx, TR, ids, thr, 10, k)["succ"], thr)
            bk = max(sweep, key=lambda z: sweep[z][0])
            # false-alarm rate: episodes whose score exceeds 0.5 at some check while not currently successful
            print(f"  {pol:7s} {split:7s} n={len(ids)} checks={len(y)} cur-succ frac {y.mean():.2f} check-AUROC {auroc(sc, y.astype(int)):.3f} | "
                  f"fixed520 {base:.3f} oracle-grid10 {oracle_grid(TR, ids, 10):.3f} | best-in-hindsight C=10 k={bk[0]} q={bk[1]} thr={sweep[bk][1]:.4g}: "
                  f"{sweep[bk][0]:.3f} ({100*(sweep[bk][0]-base):+.1f})")
