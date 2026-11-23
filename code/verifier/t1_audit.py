"""T1 audit from per-step traces (held-out stored traces; training replay traces). Zero GPU.
- once_by_H vs success_at_H at H = 520 and 700; undo = once_by_H - at_H (successes after H excluded by construction)
- hold-for-N: success counted only if the flag stays on for >= N consecutive steps (N = 1, 10, 25, 50)
- success-window durations (steps) of windows that end before 700 (undone windows) vs windows that last to the end
- frame 699 vs step 700 label: how often tr[698] != tr[699]"""
import sys, json
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *

def windows(tr):
    w, s = [], None
    for i, v in enumerate(tr):
        if v and s is None: s = i
        if not v and s is not None: w.append((s, i)); s = None
    if s is not None: w.append((s, len(tr)))
    return w

for pol in ("fastwam", "pi05"):
    for split, trials in (("heldout", (0,)), ("heldout", (0, 1, 2)), ("train", (0, 1, 2))):
        T = []
        for e in episodes(pol, split):
            if e["trial"] not in trials: continue
            tr = trace(e)
            if tr is None: continue
            if split == "train":
                s = int(tr.argmax()) + 1 if tr.any() else -1
                if s != e["first_success_step"] or bool(tr[-1]) != e["success_at_end"]: continue
            T.append(tr)
        T = np.array(T); n = len(T)
        out = [f"[{pol} {split} trials {trials}] n={n}"]
        for H in (520, 700):
            once = T[:, :H].any(1).mean(); at = T[:, H - 1].mean()
            out.append(f"H={H}: once {100*once:.1f} at {100*at:.1f} undo {100*(once-at):.1f} pts ({int(round((once-at)*n))}/{int(round(once*n))} = {100*(once-at)/max(once,1e-9):.1f}% of successes)")
        hold = []
        for N in (1, 10, 25, 50):
            ok = [any(b - a >= N for a, b in windows(tr)) for tr in T]
            hold.append(f"N={N}: {100*np.mean(ok):.1f}")
        out.append("hold-for-N once (by 700): " + ", ".join(hold))
        und, last = [], []
        for tr in T:
            for a, b in windows(tr):
                (last if b == 700 else und).append(b - a)
        q = lambda a: f"n={len(a)} median {np.median(a):.0f} [p10 {np.percentile(a,10):.0f}, p90 {np.percentile(a,90):.0f}], <=5 steps {np.mean(np.array(a)<=5)*100:.0f}%" if a else "n=0"
        out.append(f"windows ending before 700 (undone/flicker): {q(und)} | windows lasting to 700: {q(last)}")
        out.append(f"frame-699 label != step-700 label: {int((T[:, 698] != T[:, 699]).sum())}/{n}")
        print("\n  ".join(out), flush=True)
