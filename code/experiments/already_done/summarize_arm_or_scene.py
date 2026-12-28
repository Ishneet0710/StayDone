"""Reads collect_arm_or_scene.py output. Tasks count equally, and intervals resample tasks. Needs no GPU.

Outcomes are those of summarize_causes.py, plus, for unfinished scenes, whether the policy then does the task (reached).
A scene is used only if the arm got within 3 cm of the end and home poses, and the script moved no object by more than 2 cm.
Probes: size of the first predicted movement (sum of the first five position commands, in controller units), and how close
it is to the prediction for the matching image and arm reading, for every mix of the two.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize_causes import interval, measure

SCENES = ("done_end", "done_lift", "done_half", "done_home", "undone_end", "undone_home")
ENDS = ("done_end", "done_home", "undone_end", "undone_home")


def usable(meta):
    return (set(ENDS) <= set(meta["options"]) and all(v < 0.03 for k, v in meta["pose_error"].items() if k in ENDS) and meta["moved_by_script"] < 0.02)


def move(chunks):
    """Mean over samples of the summed first five position commands."""
    return chunks[:, :5, :3].sum(1).mean(0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows, probes, runs, kept = {}, {}, 0, 0
    for path in sorted(q for f in args.input for q in f.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            m = json.loads(str(d["metadata"]))
            runs += 1
            if not usable(m):
                continue
            kept += 1
            for o in SCENES:
                if o in m["options"]:
                    goal = d[f"{o}_goal"]
                    r = measure(goal, d[f"{o}_arm"], d[f"{o}_objects"], m["names"], m["movable"], m["in_goal"], m["to_move"])
                    if o.startswith("undone"):
                        r["reached"] = bool(goal.any())
                    rows.setdefault(o, []).append((m["task"], r))
            for a in ENDS:
                for s in ENDS:
                    v = move(d[f"probe/{a}/{s}"])
                    probes.setdefault(f"image {a}, state {s}", []).append(
                        (m["task"], dict(size=float(np.linalg.norm(v)),
                                         from_image=float(np.linalg.norm(v - move(d[f"probe/{a}/{a}"]))),
                                         from_state=float(np.linalg.norm(v - move(d[f"probe/{s}/{s}"]))))))
    out = dict(runs=runs, used=kept, scenes={}, probes={})
    print(out["runs"], "runs,", kept, "used")
    for kind, table in (("scenes", rows), ("probes", probes)):
        for o, r in table.items():
            tasks = np.array([t for t, _ in r])
            out[kind][o] = {k: interval(np.array([float(x[k]) for _, x in r]), tasks, np.random.default_rng(0)) for k in r[0][1]}
            print(o, len(r), {k: [round(x, 3) for x in v] for k, v in out[kind][o].items()})
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
