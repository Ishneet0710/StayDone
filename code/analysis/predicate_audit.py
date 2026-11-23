"""Predicate/horizon audit on held-out fixed-horizon traces (all attempts): flicker vs stable undo, hold-for-N success,
once_by_H - success_at_H at the benchmark cap, per-base-task concentration."""
import glob, re, json, numpy as np
from collections import Counter
for run in ("fastwam_heldout_fixedH", "pi05_heldout_fixedH"):
    R = f"/mnt/nas/ishneet/qplan/data/rollouts/{run}"
    L = json.load(open(f"{R}/oracle_labels.json")); base = {}
    for v in L.values(): base[(int(v["task_id"]), int(v["trial"]))] = v.get("base")
    S, K = [], []
    for f in glob.glob(f"{R}/**/*.npz", recursive=True):
        m = re.search(r"task(\d+)[/_]trial(\d+)", f)
        if not m: continue
        z = np.load(f, allow_pickle=True); tr = (z["success_trace"] if "success_trace" in z.files else z["succ_trace"]).astype(bool)
        S.append(np.pad(tr, (0, max(0, 700 - len(tr))), mode="edge")[:700]); K.append((int(m.group(1)), int(m.group(2))))
    S = np.array(S); n = len(S)
    def runs(v):
        out = []; i = 0
        while i < len(v):
            if v[i]:
                j = i
                while j < len(v) and v[j]: j += 1
                out.append((i, j - i)); i = j
            else: i += 1
        return out
    print(f"\n=== {run}: {n} episodes (all attempts)")
    for H in (520, 700):
        once = S[:, :H].any(1).mean(); at = S[:, H - 1].mean()
        print(f"  H={H}: once_by_H {once:.3f}  at_H {at:.3f}  gap {100*(once-at):.1f} pts")
    for N in (1, 10, 25, 50):
        held = [any(l >= N for _, l in runs(v)) for v in S]
        print(f"  hold-for-{N:2d}: ever held {np.mean(held):.3f}")
    ever = [v for v in S if v.any()]
    fr = [runs(v)[0][1] for v in ever]
    lost = [v for v in ever if not v[np.argmax(v):].all()]
    first_run = np.array([runs(v)[0][1] for v in lost])
    print(f"  ever-successful {len(ever)}; lose success at least once {len(lost)} ({len(lost)/len(ever):.3f}); unsuccessful at 700 {sum(not v[-1] for v in ever)} ({sum(not v[-1] for v in ever)/len(ever):.3f})")
    print(f"  first success-run length among those that lose it: p10 {np.percentile(first_run,10):.0f}, median {np.median(first_run):.0f}, p90 {np.percentile(first_run,90):.0f}; <10 steps {np.mean(first_run<10):.2f}, <25 {np.mean(first_run<25):.2f}")
    stable = [v for v in ever if any(l >= 25 for _, l in runs(v)) and not v[-1]]
    print(f"  STABLE undo (held >=25 steps at some point, unsuccessful at 700): {len(stable)}/{len(ever)} ({len(stable)/len(ever):.3f}); of all episodes {len(stable)/n:.3f}")
    flick_only = [v for v in ever if not any(l >= 10 for _, l in runs(v))]
    print(f"  flicker-only successes (never held >=10 steps): {len(flick_only)}/{len(ever)} ({len(flick_only)/len(ever):.3f})")
    # per base task: stable undo count
    c = Counter(); t = Counter()
    for v, k in zip(S, K):
        b = base.get(k); t[b] += 1
        if any(l >= 25 for _, l in runs(v)) and not v[-1]: c[b] += 1
    print("  stable undo by base task:", {b: f"{c[b]}/{t[b]}" for b in sorted(t, key=lambda x: str(x))})
