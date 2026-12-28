"""Reads collect_control_poses.py output. Tasks count equally, and intervals resample tasks. Needs no GPU.

A comparison of two poses uses the scenes where the arm got within 3 cm of both, the script moved no object by more than
2 cm on the way to either, and, for a mirrored pose, the two poses are at least 10 cm apart.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize_causes import interval, measure

PLACES = ("end", "end_lift", "mirror", "mirror_lift", "half")
PAIRS = [("mirror", "end"), ("mirror_lift", "end_lift"), ("end_lift", "end"), ("half", "end")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for path in sorted(q for f in args.input for q in f.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            m = json.loads(str(d["metadata"]))
            good = {}
            for o in PLACES:
                if m["pose_error"][o] < 0.03 and m["moved_by_script"][o] < 0.02 and not d[f"{o}_goal"][0]:
                    r = measure(d[f"{o}_goal"], d[f"{o}_arm"], d[f"{o}_objects"], m["names"], m["movable"], m["in_goal"], m["to_move"])
                    good[o] = dict(completes=bool(d[f"{o}_goal"].any()), wrong_object=r["wrong_object"], far=r["far"])
            rows.append((m["task"], m["mirror_gap"], good))
    out = dict(runs=len(rows), places={}, differences={})
    print(len(rows), "runs")
    for o in PLACES:
        v = [(t, g[o]) for t, _, g in rows if o in g]
        out["places"][o] = {k: interval(np.array([float(x[k]) for _, x in v]), np.array([t for t, _ in v]), np.random.default_rng(0)) for k in v[0][1]}
        print(o, len(v), {k: [round(x, 3) for x in q] for k, q in out["places"][o].items()})
    for a, b in PAIRS:
        v = [(t, g[a]["completes"], g[b]["completes"]) for t, gap, g in rows if a in g and b in g and ("mirror" not in a or gap >= 0.10)]
        tasks = np.array([t for t, _, _ in v])
        out["differences"][f"{a} - {b}"] = dict(runs=len(v), tasks=len(set(tasks)), **{
            k: interval(np.array([float(f(x)) for x in v]), tasks, np.random.default_rng(0))
            for k, f in ((a, lambda x: x[1]), (b, lambda x: x[2]), ("difference", lambda x: float(x[1]) - float(x[2])))})
        print(a, "-", b, {k: [round(x, 3) for x in q] if isinstance(q, list) else q for k, q in out["differences"][f"{a} - {b}"].items()})
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
