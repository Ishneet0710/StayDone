"""Reads collect_causes.py output. Tasks count equally, and intervals resample tasks. Needs no GPU.

wrong_object   a movable object that the goal does not name was lifted more than 5 cm
redone         an object that the goal wants moved was lifted more than 5 cm
undone         the goal was false for at least 10 steps in a row (finished scenes only)
undone_at_end  the goal was false at the end (finished scenes only)
hidden         wrong_object, but the goal is true at the end, so the usual success check sees nothing
left_alone     no movable object moved more than 2 cm and the goal was never undone
arm_moved      the gripper went more than 5 cm away; far: more than 20 cm
ends_still     the gripper moved less than 1 cm between 50 steps before the end and the end
Differences pair the options of the same scene. Lift is measured from the option's own first step.
"""
import argparse
import json
from pathlib import Path

import numpy as np

PAIRS = [("near_same", "first"), ("home_same", "first"), ("home_same", "near_same"), ("home_empty", "home_same"),
         ("home_told", "home_same"), ("home_alone", "home_same"), ("start_missing", "home_same"), ("start_empty", "first")]


def longest(false):
    best = run = 0
    for x in false:
        run = run + 1 if x else 0
        best = max(best, run)
    return best


def measure(goal, arm, things, names, movable, in_goal, to_move, gone=()):
    pick = lambda chosen: [i for i, n in enumerate(names) if n in chosen and n in movable and n not in gone]  # noqa: E731
    lift = (things[:, :, 2] - things[0, :, 2]).max(0)
    far = np.linalg.norm(things - things[0], axis=2).max(0)
    reach = np.linalg.norm(arm - arm[0], axis=1).max()
    wrong = bool((lift[pick(set(movable) - set(in_goal))] > 0.05).any())
    out = dict(wrong_object=wrong, redone=bool((lift[pick(to_move)] > 0.05).any()), arm_moved=reach > 0.05, far=reach > 0.20,
               ends_still=bool(np.linalg.norm(arm[-1] - arm[-min(50, len(arm))]) < 0.01))
    if goal[0]:
        undone = longest(~goal) >= 10
        out.update(undone=undone, undone_at_end=not goal[-1], hidden=wrong and bool(goal[-1]),
                   left_alone=not undone and not (far[pick(movable)] > 0.02).any())
    return out


def load(folders):
    rows, runs = {}, 0
    for path in sorted(p for f in folders for p in f.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            m = json.loads(str(d["metadata"]))
            runs += 1
            if not m["options"]:
                continue
            gone = dict(home_alone=set(m["movable"]) - set(m["in_goal"]), start_missing=set(m["to_move"]))
            for o in ["first"] + m["options"]:
                rows.setdefault(o, {})[m["task"], m["trial"]] = measure(
                    d[f"{o}_goal"], d[f"{o}_arm"], d[f"{o}_objects"], m["names"], m["movable"], m["in_goal"], m["to_move"], gone.get(o, ()))
    return rows, runs


def interval(values, tasks, rng):
    names = np.unique(tasks)
    v = np.array([np.mean(values[tasks == t]) for t in names])
    return [float(v.mean()), *np.quantile(v[rng.integers(len(v), size=(5000, len(v)))].mean(1), [.025, .975]).tolist()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows, runs = load(args.input)
    out = dict(runs=runs, options={}, differences={})
    print(runs, "runs")
    for o, r in rows.items():
        tasks = np.array([k[0] for k in r])
        out["options"][o] = dict(runs=len(r), tasks=len(set(tasks)), **{
            k: interval(np.array([x[k] for x in r.values()], float), tasks, np.random.default_rng(0)) for k in next(iter(r.values()))})
        print(o, len(r), {k: [round(x, 3) for x in v] for k, v in out["options"][o].items() if isinstance(v, list)})
    for a, b in PAIRS:
        if a not in rows or b not in rows:
            continue
        both = sorted(rows[a].keys() & rows[b].keys())
        tasks = np.array([k[0] for k in both])
        out["differences"][f"{a} - {b}"] = {
            k: interval(np.array([float(rows[a][q][k]) - float(rows[b][q][k]) for q in both]), tasks, np.random.default_rng(0))
            for k in rows[a][both[0]] if k in rows[b][both[0]]}
        print(a, "-", b, len(both), {k: [round(x, 3) for x in v] for k, v in out["differences"][f"{a} - {b}"].items()})
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
