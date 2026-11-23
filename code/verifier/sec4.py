"""(c) Sec IV on all 1,041 FastWAM held-out rollouts: within-task AUROC (pairs within base task, ties 1/2), targets ever-successful
(once) AND success-at-end (end), on cut recordings (score at the first check at/after first success; never-successful = full) and full
recordings. Robometer: prefix scores every 50 steps (prog_last + succ_last, as analysis/leak_and_orders.py). TOPReward-32B: full-episode
scores only (no prefix scores -> no cut column). Heads: deployed dense / trunc / main logits (cut = first check >= first success).
Length-matched control (Robometer, zero rescoring): each never-successful episode is truncated at a length drawn from the cut-length
distribution of successful episodes of the same base task (all lengths are 50-step multiples, so cached prefix scores suffice);
AUROC averaged over 50 draws. Also per-task undo breakdown (held-out + fresh, both policies)."""
import json, sys, glob, re
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from retry_matched import ext
from t2_metrics import wauroc

out = []; P = lambda s: (print(s, flush=True), out.append(s))
pol = "fastwam"; run = RUNS[(pol, "heldout")]
tr = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "heldout")}
once = {k: bool(v.any()) for k, v in tr.items()}; end = {k: bool(v[-1]) for k, v in tr.items()}
first = {k: (int(v.argmax()) + 1 if v.any() else None) for k, v in tr.items()}
# Robometer prefix
rb = {}
for k in tr:
    f = R / run / "prefix_scores" / "robometer_4b" / f"trial{k[1]}_task{k[0]}.json"
    if f.exists():
        p = json.load(open(f)); rb[k] = (np.array(p["t"]), np.array(p["succ_last"]) + np.array(p["prog_last"]))
keys = sorted(rb)
def cut_idx(t, k):
    if first[k] is None: return len(t) - 1
    i = int(np.searchsorted(t, first[k])); return min(i, len(t) - 1)
rcut = {k: rb[k][1][cut_idx(rb[k][0], k)] for k in keys}; rfull = {k: rb[k][1][-1] for k in keys}
lcut = {k: -rb[k][0][cut_idx(rb[k][0], k)] for k in keys}
P(f"## Sec IV, FastWAM held-out all attempts: n={len(tr)}, Robometer prefix-scored {len(keys)}")
P(f"  Robometer-4B: cut vs once {wauroc(keys, rcut, once):.3f} | full vs once {wauroc(keys, rfull, once):.3f} | cut vs end {wauroc(keys, rcut, end):.3f} | full vs end {wauroc(keys, rfull, end):.3f}")
P(f"  length only (cut recordings): vs once {wauroc(keys, lcut, once):.3f} | vs end {wauroc(keys, lcut, end):.3f}")
# length-matched: failures truncated to a same-task success-cut length
rng = np.random.default_rng(0); succ_len = {}
for k in keys:
    if first[k] is not None: succ_len.setdefault(BASE[k[0]], []).append(int(rb[k][0][cut_idx(rb[k][0], k)]))
vals_o, vals_e, vals_l = [], [], []
for d in range(50):
    sc, ln = {}, {}
    for k in keys:
        t, s = rb[k]
        if first[k] is not None: sc[k] = rcut[k]; ln[k] = -t[cut_idx(t, k)]
        else:
            L = rng.choice(succ_len[BASE[k[0]]]); i = min(int(np.searchsorted(t, L)), len(t) - 1); sc[k] = s[i]; ln[k] = -t[i]
    vals_o.append(wauroc(keys, sc, once)); vals_l.append(wauroc(keys, ln, once))
P(f"  Robometer length-matched cut recordings (failures truncated to same-task success-cut lengths, 50 draws): vs once {np.mean(vals_o):.3f} "
  f"(range {np.min(vals_o):.3f}-{np.max(vals_o):.3f}); length-only on these {np.mean(vals_l):.3f}  [no rescoring needed: 50-step prefix scores cached]")
for key, nm in (("s_top", "TOPReward s_top"), ("yn", "TOPReward yn")):
    d = ext(pol, "heldout", "topreward_32b", key); kk = sorted(d)
    P(f"  {nm} (full-episode only; n={len(kk)}): vs once {wauroc(kk, d, once):.3f} | vs end {wauroc(kk, d, end):.3f}")
st, yn = ext(pol, "heldout", "topreward_32b", "s_top"), ext(pol, "heldout", "topreward_32b", "yn"); kk = sorted(set(st) & set(yn))
z = {}
for b in range(10):
    kb = [k for k in kk if BASE[k[0]] == b]
    if not kb: continue
    a1 = np.array([st[k] for k in kb]); a2 = np.array([yn[k] for k in kb])
    for k, x1, x2 in zip(kb, (a1 - a1.mean()) / (a1.std() + 1e-9), (a2 - a2.mean()) / (a2.std() + 1e-9)): z[k] = x1 + x2
P(f"  TOPReward s_top+yn (within-task z-sum; n={len(kk)}): vs once {wauroc(kk, z, once):.3f} | vs end {wauroc(kk, z, end):.3f}")
for p_ in ("fastwam", "pi05"):
    trp = {(e["task_id"], e["trial"]): trace(e) for e in episodes(p_, "heldout")}
    on = {k: bool(v.any()) for k, v in trp.items()}; en = {k: bool(v[-1]) for k, v in trp.items()}
    for cand in ("dense", "main", "trunc"):
        S = {tuple(map(int, k.split("_"))): v for k, v in json.loads((V / "crossfit2" / f"deployed_{p_}_{cand}_on_{p_}_heldout.json").read_text()).items()}
        ks = sorted(k for k in S if "699" in S[k] and k in trp)
        fin = {k: S[k]["699"] for k in ks}
        def cut(k):
            v = trp[k]
            if not v.any(): return S[k]["699"]
            s = int(v.argmax()) + 1; c = [int(t) for t in S[k] if int(t) >= s]
            return S[k][str(min(c))] if c else S[k]["699"]
        cu = {k: cut(k) for k in ks}
        P(f"  [{p_}] head {cand:5s}: cut vs once {wauroc(ks, cu, on):.3f} | full vs once {wauroc(ks, fin, on):.3f} | cut vs end {wauroc(ks, cu, en):.3f} | full vs end {wauroc(ks, fin, en):.3f}")
# per-task undo breakdown
P("\n## Per-task undo breakdown (counts; undo@H = success reached by H but not at H)")
for p_ in ("fastwam", "pi05"):
    for split in ("heldout", "fresh"):
        rows = {b: [0, 0, 0, 0] for b in range(10)}
        for e in episodes(p_, split):
            v = trace(e); b = e["base"]; rows[b][0] += 1
            rows[b][1] += bool(v[:520].any()) and not v[519]; rows[b][2] += bool(v.any()) and not v[-1]
            rows[b][3] += bool(v[:520].any())
        P(f"  [{p_} {split}] base: n / once@520 / undo@520 / undo@700 -> " + "; ".join(f"{b}: {r[0]}/{r[3]}/{r[1]}/{r[2]}" for b, r in rows.items()))
(V / "crossfit2" / "sec4.txt").write_text("\n".join(out))
