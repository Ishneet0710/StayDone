"""Reads collect_checked.py output. Tasks count equally, and intervals resample tasks. Needs no GPU.

From an ordinary start:
  within_limit   the goal was true at some step within the time limit (the usual benchmark success)
  true_at_end    the goal is still true at 1.5 times the limit, so it was reached and not undone
  held_too_soon  the check ever held the arm while the goal was not true
From a finished scene with the arm at its first pose: the outcomes of summarize_causes.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize_causes import interval, measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    pairs = {"start": [], "home": []}
    for path in sorted(q for f in args.input for q in f.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            m = json.loads(str(d["metadata"]))
            for place in pairs:
                if f"{place}_checked" not in m["options"]:
                    continue
                both = []
                for way in ("plain", "checked"):
                    o = f"{place}_{way}"
                    goal, hold = d[f"{o}_goal"], d[f"{o}_holding"]
                    r = measure(goal, d[f"{o}_arm"], d[f"{o}_objects"], m["names"], m["movable"], m["in_goal"], m["to_move"])
                    if place == "start":
                        r = dict(within_limit=bool(goal[:m["limit"] + 1].any()), true_at_end=bool(goal[-1]),
                                 held_too_soon=bool((hold & ~goal[:-1]).any()), wrong_object=r["wrong_object"], ends_still=r["ends_still"])
                    both.append({k: float(v) for k, v in r.items()})
                pairs[place].append((m["task"], *both))
    out = {}
    for place, rows in pairs.items():
        if not rows:
            continue
        tasks = np.array([r[0] for r in rows])
        out[place] = dict(runs=len(rows), tasks=len(set(tasks)))
        print(place, len(rows), "runs", len(set(tasks)), "tasks")
        for k in rows[0][1]:
            a, b = (np.array([r[i][k] for r in rows]) for i in (1, 2))
            out[place][k] = {n: interval(v, tasks, np.random.default_rng(0)) for n, v in (("plain", a), ("checked", b), ("difference", b - a))}
            print(f"  {k:14s}", *[f"{n} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for n, v in out[place][k].items()])
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
