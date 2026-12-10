"""Count current-vs-after-hold label disagreements in replayed rollouts (collect.py format).

done->failed : goal holds at the stop (y=1) but not after the 100-step hold
failed->done : goal does not hold at the stop (y=0) but holds after the hold
Reports totals, rollouts and tasks covered, per stop kind, and per task. Usage: count_disagreements.py DIR OUT.json
"""
import glob
import json
import sys
from collections import Counter, defaultdict

import numpy as np

rows = []
for path in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    with np.load(path, allow_pickle=False) as d:
        meta, trace = json.loads(str(d["metadata"])), d["trace"]
    kinds = meta.get("stop_kinds", {s: ["fixed"] for s in meta["hold_success"]})
    for s, hold in meta["hold_success"].items():
        rows.append(dict(task=f'{meta["suite"]}/{meta["task_id"]:02d}', rollout=f'{meta["suite"]}_{meta["task_id"]:02d}_{meta["attempt"]:03d}',
                         step=int(s), kinds=kinds[s], y=int(trace[int(s) - 1]), hold=int(hold)))


def summary(sel):
    out = {}
    for name, cond in (("done_to_failed", lambda r: r["y"] == 1 and r["hold"] == 0),
                       ("failed_to_done", lambda r: r["y"] == 0 and r["hold"] == 1)):
        hit = [r for r in sel if cond(r)]
        out[name] = dict(clips=len(hit), rollouts=len({r["rollout"] for r in hit}), tasks=len({r["task"] for r in hit}))
    out["clips"] = len(sel)
    out["rollouts"] = len({r["rollout"] for r in sel})
    out["tasks"] = len({r["task"] for r in sel})
    out["clips_per_rollout"] = round(len(sel) / max(1, out["rollouts"]), 2)
    return out


report = {"all_stops": summary(rows), "fixed_stops_only": summary([r for r in rows if "fixed" in r["kinds"]]),
          "event_stops_only": summary([r for r in rows if any(k != "fixed" for k in r["kinds"])]), "by_kind": {}, "by_task": {}}
for kind in sorted({k for r in rows for k in r["kinds"]}):
    report["by_kind"][kind] = summary([r for r in rows if kind in r["kinds"]])
for task in sorted({r["task"] for r in rows}):
    s = summary([r for r in rows if r["task"] == task])
    report["by_task"][task] = {"done_to_failed": s["done_to_failed"]["clips"], "failed_to_done": s["failed_to_done"]["clips"],
                               "clips": s["clips"], "rollouts": s["rollouts"]}
json.dump(report, open(sys.argv[2], "w"), indent=1)
a = report["all_stops"]
print(f'{a["rollouts"]} rollouts, {a["tasks"]} tasks, {a["clips"]} clips ({a["clips_per_rollout"]}/rollout)')
for name in ("done_to_failed", "failed_to_done"):
    print(f'{name}: {a[name]["clips"]} clips in {a[name]["rollouts"]} rollouts across {a[name]["tasks"]} tasks')
print("by kind:", {k: (v["done_to_failed"]["clips"], v["failed_to_done"]["clips"], v["clips"]) for k, v in report["by_kind"].items()})
print("tasks with any disagreement:", sum(1 for v in report["by_task"].values() if v["done_to_failed"] + v["failed_to_done"] > 0), "/", len(report["by_task"]))
