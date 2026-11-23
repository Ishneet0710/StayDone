"""Headroom check for an early-exit STOP controller: oracle stops at the first check where env success is true
(checks every C steps, before T0), else falls back to T0. Compare with fixed T0. Held-out attempt 1 (diagnostic only)."""
import sys, glob, re, numpy as np
for run in ("fastwam_heldout_fixedH", "pi05_heldout_fixedH"):
    S = []
    for f in glob.glob(f"/mnt/nas/ishneet/qplan/data/rollouts/{run}/**/*.npz", recursive=True):
        m = re.search(r"task(\d+)[/_]trial(\d+)", f)
        if not m or int(m.group(2)) != 0: continue
        z = np.load(f, allow_pickle=True); tr = (z["success_trace"] if "success_trace" in z.files else z["succ_trace"]).astype(bool)
        S.append(np.pad(tr, (0, max(0, 700 - len(tr))), mode="edge")[:700])
    S = np.array(S); print(f"{run}: n {len(S)}  once {S.any(1).mean():.3f}  end700 {S[:, -1].mean():.3f}")
    for T0 in (520, 700):
        base = S[:, T0 - 1].mean()
        for C in (50, 10, 1):
            res = []
            for v in S:
                hit = next((t for t in range(C, T0 + 1, C) if v[t - 1]), None)
                res.append(v[(hit or T0) - 1])
            print(f"  T0={T0} fixed {base:.3f} | oracle early-exit every {C:2d} steps {np.mean(res):.3f} (headroom +{100*(np.mean(res)-base):.1f})")
