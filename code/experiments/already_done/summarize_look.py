"""Reads collect_look.py output. Tasks count equally, and intervals resample tasks. Needs no GPU.

  success        the goal is true when the time is up
  clean_success  the same, and no object that the goal does not name was ever lifted more than 5 cm
  wrong_object   such an object was lifted
  arm_stops      the gripper moved less than 1 cm between 50 steps before the end and the end
"""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize_causes import interval, measure

METHODS = ("once", "stop", "retry", "look", "perfect")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows, looks, tasks, tries = {m: [] for m in METHODS}, [], [], {m: [] for m in METHODS}
    for path in sorted(q for f in args.input for q in f.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            m = json.loads(str(d["metadata"]))
            tasks.append(m["task"])
            for o in METHODS:
                goal = d[f"{o}_goal"]
                r = measure(goal, d[f"{o}_arm"], d[f"{o}_objects"], m["names"], m["movable"], m["in_goal"], m["to_move"])
                rows[o].append(dict(success=float(goal[-1]), clean_success=float(goal[-1] and not r["wrong_object"]),
                                    wrong_object=float(r["wrong_object"]), arm_stops=float(r["ends_still"])))
                tries[o].append(m["attempts"][o])
            looks += [(m["task"], score > 0, goal) for score, goal in m["looks"]["look"]]
    tasks = np.array(tasks)
    out = dict(runs=len(tasks), tasks=len(set(tasks)), methods={}, differences={}, check={})
    print(len(tasks), "runs", len(set(tasks)), "tasks")
    for o in METHODS:
        out["methods"][o] = {k: interval(np.array([r[k] for r in rows[o]]), tasks, np.random.default_rng(0)) for k in rows[o][0]}
        out["methods"][o]["attempts"] = float(np.mean(tries[o]))
        print(f"{o:8s}", {k: [round(x, 3) for x in v] if isinstance(v, list) else round(v, 2) for k, v in out["methods"][o].items()})
    for o in METHODS:
        if o != "look":
            out["differences"][f"look - {o}"] = {k: interval(np.array([a[k] - b[k] for a, b in zip(rows["look"], rows[o])]), tasks,
                                                              np.random.default_rng(0)) for k in ("success", "clean_success", "wrong_object")}
            print("look -", o, {k: [round(x, 3) for x in v] for k, v in out["differences"][f"look - {o}"].items()})
    for goal, name in ((True, "finished scenes called finished"), (False, "unfinished scenes called finished")):
        v = [s for _, s, g in looks if g == goal]
        out["check"][name] = [int(sum(v)), len(v)]
        print(name, sum(v), "of", len(v))
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
