"""Offline causal replay of STOP and STOP+RETRY controllers on held-out fixed-horizon attempt triples.
Stop rule (label-free): check every 50 steps using only the video prefix; stop at the first check where the reward
says done (succ_last > thr, optionally on k consecutive checks). Outcome = env success at the stop step.
Controller: attempt 1; accept if the detector stopped it; else reset and try again; attempt 3 is kept regardless.
Baselines: fixed horizon T (label-free), gripper heuristic, perfect stopper (= success_once), oracle any-of-3.
usage: python stop_retry.py RUN [reward=robometer_4b]"""
import sys, json, glob, re, numpy as np
run = sys.argv[1]; rew = sys.argv[2] if len(sys.argv) > 2 else "robometer_4b"
R = f"/mnt/nas/ishneet/qplan/data/rollouts/{run}"
eps = {}
for f in glob.glob(f"{R}/**/*.npz", recursive=True):
    m = re.search(r"task(\d+)[/_]trial(\d+)", f)
    if not m: continue
    z = np.load(f, allow_pickle=True); tr = z["success_trace"].astype(bool)
    act = z["actions_exec"] if "actions_exec" in z.files else None
    key = (int(m.group(1)), int(m.group(2)))
    pf = f"{R}/prefix_scores/{rew}/trial{key[1]}_task{key[0]}.json"
    try: p = json.load(open(pf))
    except FileNotFoundError: continue
    eps[key] = dict(tr=np.pad(tr, (0, max(0, 700 - len(tr))), mode="edge")[:700], act=act, t=np.array(p["t"]),
                    s=np.array(p["succ_last"]), g=np.array(p["prog_last"]))
print(f"{run} [{rew}]: {len(eps)} episodes with prefix scores")

def stop_step(e, thr, k=1, head="s"):
    x = e[head] > thr; run_ = 0
    for i, ok in enumerate(x):
        run_ = run_ + 1 if ok else 0
        if run_ >= k: return int(e["t"][i])
    return None

def gripper_stop(e, k=40, eps_=0.02):
    a = e["act"]
    if a is None: return None
    still = (np.abs(a[:, :3]).max(1) < eps_) & (a[:, 6] < 0)   # open gripper (LIBERO: -1 = open) and near-zero motion
    run_ = 0
    for t, ok in enumerate(still):
        run_ = run_ + 1 if ok else 0
        if run_ >= k: return t + 1
    return None

def outcome(e, st): return bool(e["tr"][(st or 700) - 1])
K = list(eps); inst = {}
for (t, k) in K: inst.setdefault(t, {})[k] = eps[(t, k)]
full = {t: d for t, d in inst.items() if len(d) == 3}
first = [d[0] for d in full.values()]
print(f"instances with 3 attempts: {len(full)}")
print(f"  first attempt: success_once {np.mean([e['tr'].any() for e in first]):.3f} | at 700 {np.mean([e['tr'][-1] for e in first]):.3f} | at 520 {np.mean([e['tr'][519] for e in first]):.3f}")
fixed = {T: np.mean([e['tr'][T-1] for e in first]) for T in range(50, 701, 10)}
bT = max(fixed, key=fixed.get); print(f"  best fixed T (label-chosen REFERENCE) {bT}: {fixed[bT]:.3f}")
for k_, e_ in ((20, .02), (40, .02), (40, .05)):
    st = [gripper_stop(e, k_, e_) for e in first]
    print(f"  gripper-open+still heuristic k={k_} eps={e_}: {np.mean([outcome(e, s) for e, s in zip(first, st)]):.3f} (stopped early {np.mean([s is not None for s in st]):.2f})")
print("  --- reward STOP on attempt 1 (single attempt, no retry) ---")
rules = [("succ>0.5", .5, 1, "s"), ("succ>0.5 x2", .5, 2, "s"), ("succ>0.3", .3, 1, "s"), ("succ>0.7", .7, 1, "s")]
for nm, thr, k, h in rules:
    st = [stop_step(e, thr, k, h) for e in first]
    o = [outcome(e, s) for e, s in zip(first, st)]
    det = [s is not None for s in st]; prec = np.mean([o_ for o_, d in zip(o, det) if d]) if any(det) else float('nan')
    print(f"  {nm:12s}: success {np.mean(o):.3f} | stopped {np.mean(det):.2f} | precision when stopped {prec:.3f} | mean steps {np.mean([s or 700 for s in st]):.0f}")
print("  --- STOP + RETRY controller (<=3 attempts) ---")
for nm, thr, k, h in rules:
    res, att, steps = [], [], []
    for d in full.values():
        used = 0
        for j in range(3):
            e = d[j]; st = stop_step(e, thr, k, h); used += (st or 700)
            if st is not None or j == 2:
                res.append(outcome(e, st)); att.append(j + 1); steps.append(used); break
    print(f"  {nm:12s}: success {np.mean(res):.3f} | attempts {np.mean(att):.2f} | env steps {np.mean(steps):.0f}")
print(f"  oracle any-of-3 (once) {np.mean([max(e['tr'].any() for e in d.values()) for d in full.values()]):.3f} | (end) {np.mean([max(e['tr'][-1] for e in d.values()) for d in full.values()]):.3f}")
