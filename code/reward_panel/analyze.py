"""python analyze.py  -> results/reward_panel/{metrics.json,table.md,chunk_curves.png}"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
rng = np.random.default_rng(0)
eps = C.episodes(); byid = {e["id"]: e for e in eps}
ids = np.array([e["id"] for e in eps]); y = np.array([e["success"] for e in eps]).astype(int)
base = np.array([e["base"] for e in eps]); axis = np.array([e["axis"] for e in eps]); Ls = np.array([e["L"] for e in eps])
# model -> (list of (name, comps, sign)) ; first is headline.  comps combined by z-sum.
HEAD = {
 "topreward_8b": ("TOPReward Qwen3-VL-8B", ["s_top", "yn"]), "topreward_32b": ("TOPReward Qwen3-VL-32B", ["s_top", "yn"]),
 "gvl_8b": ("GVL (Qwen3-VL-8B, zero-shot)", ["final"]), "robometer_4b": ("Robometer-4B (progress head, last frame)", ["prog_last"]),
 "robometer_4b_libero": ("Robometer-4B-LIBERO [in-domain] (progress, last)", ["prog_last"]),
 "robometer_4b_8f": ("Robometer-4B, 8 input frames (progress, last)", ["prog_last"]), "robometer_4b_libero_8f": ("Robometer-4B-LIBERO [in-domain], 8 input frames", ["prog_last"]),
 "roboreward_8b": ("RoboReward-8B (expected score)", ["exp_score"]), "roboreward_4b": ("RoboReward-4B (expected score)", ["exp_score"]),
 "da_8b": ("D&A (Qwen3-VL-8B)", ["final"]), "yesno_8b": ("Yes/No judge (Qwen3-VL-8B, generated)", ["yes"])}
VARIANTS = {"topreward_8b": [("s_top only", ["s_top"]), ("yn only", ["yn"]), ("m_last only", ["m_last"])], "topreward_32b": [("s_top only", ["s_top"]), ("yn only", ["yn"]), ("m_last only", ["m_last"])],
 "robometer_4b": [("success head (last)", ["succ_last"]), ("success head (max)", ["succ_max"])], "robometer_4b_libero": [("success head (last)", ["succ_last"]), ("success head (max)", ["succ_max"])],
 "roboreward_8b": [("argmax score", ["argmax_score"])], "roboreward_4b": [("argmax score", ["argmax_score"])],
 "gvl_8b": [("last frame only", ["last1"])], "da_8b": [("mean last 2", ["last2"])], "yesno_8b": [("logit Yes-No", ["yn_logit"])]}
def ld(m, tag):
    p = f"{C.OUT}/{m}/jobs/{tag}.json"; return json.load(open(p)) if os.path.exists(p) else None
def z(x, m=None):
    x = np.asarray(x, float); return (x - x.mean()) / (x.std() + 1e-9)
def comb(M, groups=None):
    """M: (n, k) component matrix -> z-sum score; z computed within `groups` (None = global)"""
    S = np.zeros(len(M))
    if groups is None: groups = np.zeros(len(M), int)
    for g in np.unique(groups):
        mk = groups == g
        for k in range(M.shape[1]): S[mk] += z(M[mk, k]) if mk.sum() > 1 else 0
    return S
def auc(yy, s):
    return roc_auc_score(yy, s) if 0 < yy.sum() < len(yy) else float("nan")
def boot(fn, nb=300):
    n = len(y); b = []
    for _ in range(nb):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            try: b.append(fn(i))
            except Exception: pass
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if b else (float("nan"),) * 2
def comp_matrix(m, comps, kind):
    """kind 'full' or lm draw d: failures replaced with truncated result where available"""
    rows, nbad = [], 0
    for e in eps:
        r = ld(m, f"full_{e['id']}")
        if kind != "full" and not e["success"]:
            r2 = ld(m, f"{kind}_{e['id']}")
            if r2 is not None: r = r2
            elif (C.lm_T(e, eps, int(kind[2:])) or 10**9) < e["L"]: r = None   # needed but not yet scored
        rows.append(None if r is None else [r["comps"].get(c, np.nan) for c in comps])
    ok = np.array([r is not None for r in rows])
    M = np.array([r if r is not None else [np.nan] * len(comps) for r in rows], float)
    bad = np.isnan(M).any(1) & ok
    for k in range(M.shape[1]):  # impute invalid parses with the median of valid
        v = M[ok & ~np.isnan(M[:, k]), k]
        M[ok & np.isnan(M[:, k]), k] = np.median(v) if len(v) else 0
    return M, ok, int(bad.sum())
def evaluate(m, comps):
    M, ok, nbad = comp_matrix(m, comps, "full")
    if ok.sum() < len(eps) * 0.98: return dict(n=int(ok.sum()), incomplete=True)
    out = dict(n=int(ok.sum()), n_fail=int((1 - y[ok]).sum()), n_invalid=nbad)
    Sg = comb(M); Sw = comb(M, base)
    out["pooled"] = auc(y, Sg); out["within_task"] = auc(y, Sw)
    out["pooled_ci"] = boot(lambda i: roc_auc_score(y[i], Sg[i])); out["within_ci"] = boot(lambda i: roc_auc_score(y[i], Sw[i]))
    pt = {}
    for t in range(10):
        mk = base == t
        if (y[mk] == 0).sum() >= 5 and (y[mk] == 1).sum() >= 5: pt[t] = auc(y[mk], Sg[mk] if False else comb(M[mk]))
    out["per_task_auc"] = pt; out["mean_task_auc"] = float(np.mean(list(pt.values()))) if pt else float("nan"); out["n_tasks_ge5"] = len(pt)
    # length-matched
    lmg, lmw = [], []
    for d in (0, 1):
        M2, ok2, _ = comp_matrix(m, comps, f"lm{d}")
        if ok2.all():
            lmg.append(auc(y, comb(M2))); lmw.append(auc(y, comb(M2, base)))
    out["lm_pooled"] = float(np.mean(lmg)) if lmg else float("nan"); out["lm_within"] = float(np.mean(lmw)) if lmw else float("nan"); out["lm_draws"] = len(lmg)
    # per axis (within-task z scores)
    out["axis"] = {}
    for a in sorted(set(axis)):
        mk = axis == a; out["axis"][a] = dict(auc=auc(y[mk], Sw[mk]), nf=int((1 - y[mk]).sum()), ns=int(y[mk].sum()))
    out["length_auc_within"] = auc(y, comb((-Ls.astype(float))[:, None], base))
    return out
def chunk_eval(m):
    R = [ld(m, f"chunk_{e['id']}") for e in C.chunk_sel(eps)]; R = [r for r in R if r and len(r.get("prog", [])) >= 3]
    if len(R) < 30: return None
    allp = np.concatenate([r["prog"] for r in R]); rngv = float(allp.max() - allp.min()) + 1e-9
    o = {}
    for lab, s in (("succ", True), ("fail", False)):
        rr = [r for r in R if byid[r["id"]]["success"] == s]
        rho = np.array([spearmanr(r["steps"], r["prog"])[0] if np.std(r["prog"]) > 0 else 0.0 for r in rr])
        o[lab] = dict(n=len(rr), rho=float(np.nanmean(rho)), rho_med=float(np.nanmedian(rho)),
                      end_minus_peak=float(np.mean([r["prog"][-1] - max(r["prog"]) for r in rr])),
                      end_minus_peak_norm=float(np.mean([(r["prog"][-1] - max(r["prog"])) / rngv for r in rr])), mean_final_norm=float(np.mean([(r["prog"][-1] - allp.min()) / rngv for r in rr])))
    o["curves"] = [dict(succ=byid[r["id"]]["success"], steps=r["steps"], prog=r["prog"]) for r in R]
    return o
def cost(m):
    g = [ld(m, f"full_{e['id']}") for e in eps]; g = [r["gpu_secs"] for r in g if r]
    return float(np.mean(g)) if g else float("nan")
if __name__ == "__main__":
    models = [m for m in HEAD if os.path.isdir(f"{C.OUT}/{m}/jobs")]
    if len(sys.argv) > 1: models = [m for m in models if m in sys.argv[1:]]
    allm = {}
    for m in models:
        name, comps = HEAD[m]; r = evaluate(m, comps); r["name"] = name; r["chunk"] = chunk_eval(m); r["gpu_s_per_ep"] = cost(m)
        r["variants"] = {vn: evaluate(m, vc) for vn, vc in VARIANTS.get(m, [])} if not r.get("incomplete") else {}
        allm[m] = r; print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("n", "pooled", "within_task", "mean_task_auc", "lm_pooled", "lm_within", "gpu_s_per_ep", "incomplete")}, flush=True)
    json.dump(allm, open(f"{C.OUT}/metrics.json", "w"), default=float, indent=1)
