"""Q1 on the TEST set (fresh 350 instances x 3 attempts per policy): reached-by-t vs successful-at-t curves, flicker and dwell
stats with the same definitions as Table I (held-out): flicker = successes whose longest success window < 10 steps (% of ever-
successful episodes); stable undo = some window >= 25 steps and false at 700 (% of all episodes); held-50 by 700.
Writes figures/data/q1_test.json."""
import sys, json
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import episodes, trace
def windows(tr):
    w, s = [], None
    for i, v in enumerate(tr):
        if v and s is None: s = i
        if not v and s is not None: w.append((s, i)); s = None
    if s is not None: w.append((s, len(tr)))
    return w
out = {}
for pol in ("fastwam", "pi05"):
    T = np.array([t for t in (trace(e) for e in episodes(pol, "fresh")) if t is not None]).astype(bool)
    n = len(T); by = np.maximum.accumulate(T, axis=1).mean(0); at = T.mean(0)
    ever = T.any(1)
    longest = np.array([max([b - a for a, b in windows(tr)] or [0]) for tr in T])
    flick = ((longest < 10) & ever).sum() / ever.sum()
    stable = np.array([any(b - a >= 25 for a, b in windows(tr)) and not tr[-1] for tr in T]).mean()
    h50 = (longest >= 50).mean()
    undone520 = (np.maximum.accumulate(T, axis=1)[:, 519] & ~T[:, 519]).mean()
    out[pol] = dict(n=n, by=(100 * by).tolist(), at=(100 * at).tolist(), flicker=100 * flick, stable_undo=100 * stable,
                    held50_by700=100 * h50, by520=100 * by[519], at520=100 * at[519], by700=100 * by[699], at700=100 * at[699], undone520=100 * undone520)
    print(pol, n, {k: round(v, 2) for k, v in out[pol].items() if not isinstance(v, list)})
json.dump(out, open("/mnt/nas/ishneet/qplan/paper/latex/figures/data/q1_test.json", "w"))
