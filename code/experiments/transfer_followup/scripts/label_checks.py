"""Free label checks from saved 100-step hold traces (no simulation).

1. Flicker: does the success predicate change value during the hold? For each clip: number of value changes in
   the hold trace, whether the last 20 hold steps are constant, and whether the final label equals the majority
   of the last 20 steps. Reported separately for agreeing clips and each disagreement direction.
2. Hold length: label after L steps (L in 1,5,10,25,50,75,100) vs the current label and vs the 100-step label.
Usage: label_checks.py OUT.json DIR [DIR...]   (LIBERO collect.py format and RoboEval/RoboCasa clip format)
"""
import glob
import json
import sys
from collections import Counter, defaultdict

import numpy as np

LENGTHS = (1, 5, 10, 25, 50, 75, 100)
report = {}
for d in sys.argv[2:]:
    clips = []
    for path in sorted(glob.glob(d + "/*.npz")):
        with np.load(path, allow_pickle=False) as z:
            ht = z["hold_traces"].astype(int)
            if "metadata" in z.files:
                meta, trace = json.loads(str(z["metadata"])), z["trace"]
                steps = [int(s) for s in z["hold_steps"]]
                kinds = meta.get("stop_kinds", {})
                task = f'{meta["suite"]}/{meta["task_id"]}'
                for s, h in zip(steps, ht):
                    clips.append((task, int(trace[s - 1]), h, kinds.get(str(s), ["fixed"])))
            else:
                recs = json.loads(str(z["records"]))
                for r, h in zip(recs, ht):
                    clips.append((f'{r["suite"]}/{r["task_id"]}', int(r["y"]), h, r.get("stop_kinds", ["dense"])))
    groups = defaultdict(list)
    for task, y, h, kinds in clips:
        g = "agree" if y == h[-1] else ("done_to_failed" if y == 1 else "failed_to_done")
        groups[g].append(h)
    flicker = {}
    for g, hs in groups.items():
        hs = np.array(hs)
        changes = np.abs(np.diff(hs, axis=1)).sum(1)
        last20 = hs[:, -20:]
        flicker[g] = dict(clips=len(hs), any_change_during_hold=int((changes > 0).sum()),
                          more_than_one_change=int((changes > 1).sum()),
                          last20_not_constant=int((last20.min(1) != last20.max(1)).sum()),
                          final_differs_from_last20_majority=int(((last20.mean(1) >= 0.5).astype(int) != hs[:, -1]).sum()))
    lengths = {}
    y = np.array([c[1] for c in clips])
    H = np.array([c[2] for c in clips])
    for L in LENGTHS:
        lab = H[:, L - 1]
        lengths[str(L)] = dict(done_to_failed=int(((y == 1) & (lab == 0)).sum()), failed_to_done=int(((y == 0) & (lab == 1)).sum()),
                               differs_from_100_step_label=int((lab != H[:, -1]).sum()))
    report[d] = dict(clips=len(clips), flicker=flicker, hold_length=lengths)
    print(d, len(clips), "clips")
    print(" flicker:", flicker)
    print(" hold length:", {L: (v["done_to_failed"], v["failed_to_done"], v["differs_from_100_step_label"]) for L, v in lengths.items()})
json.dump(report, open(sys.argv[1], "w"), indent=1)
