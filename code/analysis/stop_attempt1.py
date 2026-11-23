"""Stopping on attempt 1 (trial 0) with any prefix scorer. Split held-out instances into halves A/B (even/odd id order);
tune the rule (score key, threshold quantile, k consecutive checks) on A, report on B, vs fixed horizons.
usage: python stop_attempt1.py RUN SCORER KEY1[,KEY2]"""
import sys, json, glob, re, numpy as np
run, rew, keys_ = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
R = f"/mnt/nas/ishneet/qplan/data/rollouts/{run}"
eps = {}
for f in glob.glob(f"{R}/**/*.npz", recursive=True):
    m = re.search(r"task(\d+)[/_]trial(\d+)", f)
    if not m or int(m.group(2)) != 0: continue
    t = int(m.group(1))
    cands = [f"{R}/prefix_scores/{rew}/trial0_task{t}.json", f"{R}/reward_scores/trial0/{rew}_prefix/jobs/prefix_{t}.json"]
    p = next((json.load(open(c)) for c in cands if glob.os.path.exists(c)), None)
    if p is None: continue
    z = np.load(f, allow_pickle=True); tr = (z["success_trace"] if "success_trace" in z.files else z["succ_trace"]).astype(bool)
    tr = np.pad(tr, (0, max(0, 700 - len(tr))), mode="edge")[:700]
    eps[t] = dict(tr=tr, t=np.array(p["t"]), **{k: np.array(p[k], float) for k in keys_})
ids = sorted(eps); A, B = ids[::2], ids[1::2]
print(f"{run} [{rew}] attempt-1 episodes with prefix scores: {len(eps)}")
def stop(e, key, thr, k):
    run_ = 0
    for i, v in enumerate(e[key]):
        run_ = run_ + 1 if v > thr else 0
        if run_ >= k: return int(e["t"][i])
    return None
def ev(S, key, thr, k): return np.mean([eps[i]["tr"][(stop(eps[i], key, thr, k) or 700) - 1] for i in S])
allv = {key: np.concatenate([e[key] for e in eps.values()]) for key in keys_}
grid = [(key, np.quantile(allv[key], q), k) for key in keys_ for q in (.5, .7, .8, .9, .95, .97, .99) for k in (1, 2, 3)]
best = max(grid, key=lambda r: ev(A, *r))
fx = {T: np.mean([eps[i]["tr"][T - 1] for i in A]) for T in range(50, 701, 10)}; bT = max(fx, key=fx.get)
print(f"  best rule on A: {best[0]} > {best[1]:.3f} x{best[2]} -> A {ev(A, *best):.3f} | B {ev(B, *best):.3f}")
print(f"  B: fixed 520 {np.mean([eps[i]['tr'][519] for i in B]):.3f} | fixed T tuned on A ({bT}) {np.mean([eps[i]['tr'][bT-1] for i in B]):.3f} | run to 700 {np.mean([eps[i]['tr'][-1] for i in B]):.3f} | perfect stop {np.mean([eps[i]['tr'].any() for i in B]):.3f}")
for key in keys_:
    print(f"  native-ish rules on ALL: {key}>0 x1 {ev(ids, key, 0.0, 1):.3f}, x2 {ev(ids, key, 0.0, 2):.3f}" if key in ('yn_logit',) else f"  {key}>0.5 x1 {ev(ids, key, .5, 1):.3f}, x2 {ev(ids, key, .5, 2):.3f}")
