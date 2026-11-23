"""RETRY on held-out triples, same instances and conventions as analysis/retry_compare.py (accept if final-score > thr, else reset;
attempt 3 forced; outcome = success at the end of the attempt, tr[-1]).  Off-the-shelf rewards use label-free q30/q50 of the
evaluated set (as retry_compare.py); the verifier heads additionally use the threshold tuned on training-side val triples."""
import json, sys
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from stop_eval import traces, load_scores, retry

def ext(run, model, key, TR):
    d = {}
    for (t, k) in TR:
        try: d[(t, k)] = {699: json.load(open(R / run / f"reward_scores/trial{k}/{model}/jobs/full_{t}.json"))["comps"][key]}
        except FileNotFoundError: pass
    return d

def val_thr(S, TRv):
    vinst = sorted({t for (t, k) in TRv if all((t, j) in TRv and (t, j) in S and 699 in S[(t, j)] for j in range(3))})
    best, bthr = (-1, 9), np.inf
    for thr in np.concatenate([[np.inf], np.unique([S[(t, j)][699] for t in vinst for j in range(3)])[::-1]]):
        s, a = retry(S, TRv, vinst, thr)
        if (s, -a) > best: best, bthr = (s, -a), thr
    return bthr

heads = sys.argv[1:] or ["head:fastwam_main", "head:pi05_main"]
for pol in ("fastwam", "pi05"):
    run = RUNS[(pol, "heldout")]; TR = traces(pol, "heldout")
    rows = {"TOPReward-32B s_top": ext(run, "topreward_32b", "s_top", TR), "TOPReward-32B yn": ext(run, "topreward_32b", "yn", TR),
            "Robometer-4B succ": ext(run, "robometer_4b", "succ_last", TR), "Robometer-4B prog": ext(run, "robometer_4b", "prog_last", TR)}
    rows = {k: v for k, v in rows.items() if len(v) > 0}
    H = {h: load_scores(h) for h in heads}
    for h in heads: rows[h] = H[h][run]
    ref = "TOPReward-32B s_top" if "TOPReward-32B s_top" in rows else "Robometer-4B succ"
    inst = sorted({t for (t, k) in TR if all((t, j) in rows[ref] for j in range(3))})
    first = np.mean([TR[(t, 0)][-1] for t in inst]); orc = np.mean([max(TR[(t, j)][-1] for j in range(3)) for t in inst])
    print(f"\n[{pol}] instances with all 3 {ref} scores: {len(inst)} | first attempt {first:.3f} | oracle any-of-3 {orc:.3f} (headroom {100*(orc-first):.1f})")
    for nm, S in rows.items():
        allv = np.array([S[(t, j)][699] for t in inst for j in range(3)])
        cells = []
        if nm.startswith("head:"):
            src = nm.split(":")[1].split("_")[0]; thr = val_thr(H[nm][RUNS[(src, "train")]], traces(src, "train"))
            s, a = retry(S, TR, inst, thr); cells.append(f"val-tuned {s:.3f} ({a:.2f} att, {100*(s-first):+.1f}, {100*(s-first)/(orc-first):.0f}% of headroom)")
        for q in (.3, .5):
            s, a = retry(S, TR, inst, np.quantile(allv, q)); cells.append(f"q{int(q*100)} {s:.3f} ({a:.2f} att, {100*(s-first):+.1f}, {100*(s-first)/(orc-first):.0f}%)")
        print(f"  {nm:22s} " + " | ".join(cells))
