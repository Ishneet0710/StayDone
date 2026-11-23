"""Label-side analysis of held-out fixed-horizon attempt triples: success_once vs success_at_T for a fixed horizon T
(the label-free 'stop after T steps' rule), oracle any-of-3, first-success -> first-undo time. Usage: python horizon_curve.py RUN"""
import sys, json, glob, numpy as np, re
run = sys.argv[1]
eps = {}
for f in glob.glob(f"/mnt/nas/ishneet/qplan/data/rollouts/{run}/**/*.npz", recursive=True):
    m = re.search(r"task(\d+)[/_]trial(\d+)", f)
    if not m: continue
    try: tr = np.load(f, allow_pickle=True)["success_trace"]
    except Exception: continue
    eps[(int(m.group(1)), int(m.group(2)))] = tr.astype(bool)
n = len(eps); T = 700
S = np.array([v[:T] if len(v) >= T else np.pad(v, (0, T - len(v)), mode="edge") for v in eps.values()])
once = S.any(1).mean(); end = S[:, -1].mean()
print(f"{run}: {n} episodes; success_once {once:.3f}  success_at_end(700) {end:.3f}")
for h in (200, 250, 300, 350, 400, 450, 500, 520, 550, 600, 650, 700):
    print(f"  stop at T={h:3d}: success_at_T {S[:, h-1].mean():.3f}   (once by T {S[:, :h].any(1).mean():.3f})")
best = max(range(50, 701, 10), key=lambda h: S[:, h-1].mean()); print(f"  best fixed T (oracle-chosen, reference only) = {best}: {S[:, best-1].mean():.3f}")
fs = [np.argmax(v) for v in S if v.any()]; undo = []
for v in S:
    if not v.any(): continue
    a = np.argmax(v); rest = v[a:]
    if (~rest).any(): undo.append(int(np.argmax(~rest)))
print(f"  undone after success: {len(undo)}/{len(fs)} ({len(undo)/max(len(fs),1):.3f}); steps from first success to first undo: median {np.median(undo) if undo else float('nan')}, p10 {np.percentile(undo,10) if undo else float('nan')}")
print(f"  first-success step: median {np.median(fs):.0f}, p90 {np.percentile(fs,90):.0f}")
# attempt-level: first attempt vs oracle any-of-3 (by instance)
inst = {}
for (t, k), v in eps.items(): inst.setdefault(t, {})[k] = v
full = {t: d for t, d in inst.items() if len(d) == 3}
for lab, fn in (("end", lambda v: v[-1]), ("once", lambda v: v.any())):
    a1 = np.mean([fn(d[0]) for d in full.values()]); a3 = np.mean([max(fn(x) for x in d.values()) for d in full.values()])
    mixed = np.mean([len({fn(x) for x in d.values()}) > 1 for d in full.values()])
    print(f"  [{lab}] instances {len(full)}: first attempt {a1:.3f}, oracle any-of-3 {a3:.3f}, mixed-outcome instances {mixed:.3f}")
