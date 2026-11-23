"""Held-out causal retry with full-episode reward scores (score available only after the attempt ends).
Accept attempt if score > thr (native succ head 0.5 or label-free quantile), else reset; attempt 3 kept.
usage: python heldout_retry.py RUN"""
import sys, json, glob, re, numpy as np
run = sys.argv[1]; R = f"/mnt/nas/ishneet/qplan/data/rollouts/{run}"
eps = {}
for f in glob.glob(f"{R}/**/*.npz", recursive=True):
    m = re.search(r"task(\d+)[/_]trial(\d+)", f)
    if not m: continue
    t, k = int(m.group(1)), int(m.group(2))
    js = f"{R}/reward_scores/trial{k}/robometer_4b/jobs/full_{t}.json"
    try: c = json.load(open(js))["comps"]
    except FileNotFoundError: continue
    zz = np.load(f, allow_pickle=True); tr = (zz["success_trace"] if "success_trace" in zz.files else zz["succ_trace"]).astype(bool)
    eps[(t, k)] = dict(end=bool(tr[-1]) if len(tr) >= 700 else bool(tr[-1]), once=bool(tr.any()), s=c["succ_last"], g=c["prog_last"])
inst = {}
for (t, k), e in eps.items(): inst.setdefault(t, {})[k] = e
full = {t: d for t, d in inst.items() if len(d) == 3}
print(f"{run}: episodes {len(eps)}, instances with 3 scored attempts {len(full)}")
allS = np.array([e["s"] for e in eps.values()]); allG = np.array([e["g"] for e in eps.values()])
for lab in ("end", "once"):
    a1 = np.mean([d[0][lab] for d in full.values()]); orc = np.mean([max(e[lab] for e in d.values()) for d in full.values()])
    rnd = np.mean([d[np.random.default_rng(i).integers(3)][lab] for i, d in enumerate(full.values())])
    print(f" [{lab}] first attempt {a1:.3f} | oracle any-of-3 {orc:.3f} | random single attempt {rnd:.3f}")
    for nm, key, thr in (("succ>0.5", "s", .5), ("succ>q50", "s", np.median(allS)), ("prog>q50", "g", np.median(allG)), ("prog>q30", "g", np.quantile(allG, .3))):
        res, att = [], []
        for d in full.values():
            for j in range(3):
                if d[j][key] > thr or j == 2: res.append(d[j][lab]); att.append(j + 1); break
        print(f"   causal retry {nm:9s}: {np.mean(res):.3f}  attempts {np.mean(att):.2f}")
    # pair accuracy on mixed instances
    num = den = 0
    for d in full.values():
        es = list(d.values())
        for i in range(3):
            for j in range(i + 1, 3):
                if es[i][lab] != es[j][lab]:
                    p, n = (es[i], es[j]) if es[i][lab] else (es[j], es[i]); den += 1
                    num += 1 if p["g"] + p["s"] > n["g"] + n["s"] else 0
    print(f"   within-instance pair accuracy (prog+succ) {num/max(den,1):.3f} over {den} pairs")
