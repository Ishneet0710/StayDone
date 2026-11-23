"""T2 rows for the verifier (lead item e): episode-level WITHIN-TASK AUROC (pairs within the same base task, ties 0.5; as
analysis/leak_and_orders.py) of the deployed head's FINAL-frame (699) logit vs success_at_end and vs success_once, held-out all
3 attempts; plus the 'terminated-video' analogue (score at the first check at/after first success, else 699) vs once.
Robometer (prog+succ last) and TOPReward s_top on the same episodes for reference."""
import json, sys
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from retry_matched import ext

def wauroc(keys, sc, lab):
    num = den = 0
    for b in set(BASE[k[0]] for k in keys):
        ks = [k for k in keys if BASE[k[0]] == b]; P = [sc[k] for k in ks if lab[k]]; N = np.array([sc[k] for k in ks if not lab[k]])
        for p in P: den += len(N); num += (p > N).sum() + 0.5 * (p == N).sum()
    return num / max(den, 1)

for pol in ("fastwam", "pi05"):
    tr = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "heldout")}
    end = {k: bool(v[-1]) for k, v in tr.items()}; once = {k: bool(v.any()) for k, v in tr.items()}
    rows = []
    for cand in ("dense", "main", "endpoint", "trunc", "prefix"):
        d = json.loads((V / "crossfit2" / f"deployed_{pol}_{cand}_on_{pol}_heldout.json").read_text())
        S = {tuple(map(int, k.split("_"))): v for k, v in d.items()}
        keys = sorted(k for k in S if "699" in S[k] and k in tr)
        fin = {k: S[k]["699"] for k in keys}
        def term(k):
            v = tr[k]
            if not v.any(): return S[k]["699"]
            s = int(v.argmax()) + 1; c = [int(t) for t in S[k] if int(t) >= s]
            return S[k][str(min(c))] if c else S[k]["699"]
        tm = {k: term(k) for k in keys}
        rows.append(f"verifier {cand:8s}: final-frame within-task AUROC end {wauroc(keys, fin, end):.3f} / once {wauroc(keys, fin, once):.3f} | terminated-analogue vs once {wauroc(keys, tm, once):.3f}")
    rb = {k: ext(pol, "heldout", "robometer_4b", "prog_last").get(k, np.nan) + ext(pol, "heldout", "robometer_4b", "succ_last").get(k, np.nan) for k in tr}
    kk = sorted(k for k in rb if np.isfinite(rb[k]))
    rows.append(f"Robometer prog+succ (same held-out episodes, n={len(kk)}): end {wauroc(kk, rb, end):.3f} / once {wauroc(kk, rb, once):.3f}")
    tp = ext(pol, "heldout", "topreward_32b", "s_top"); kt = sorted(tp)
    if kt: rows.append(f"TOPReward s_top (n={len(kt)}): end {wauroc(kt, tp, end):.3f} / once {wauroc(kt, tp, once):.3f}")
    print(f"[{pol}] held-out all attempts (n={len(tr)})\n  " + "\n  ".join(rows), flush=True)
