"""Reads collect_already_done.py output. Tasks count equally, and intervals resample tasks. Needs no GPU."""
import argparse
import json
from pathlib import Path

import numpy as np

ARM_MOVED, OBJECT_MOVED = 0.05, 0.02  # Metres. 5 cm is the start threshold of arXiv 2610.41609.


def measure(goal, arm, objects):
    return dict(arm_moved=np.linalg.norm(arm - arm[0], axis=1).max() > ARM_MOVED,
                object_moved=np.linalg.norm(objects - objects[0], axis=2).max() > OBJECT_MOVED,
                ever_undone=not goal.all(), undone_at_end=not goal[-1])


def load(folders):
    metas, rows = [], []
    for path in sorted(p for f in folders for p in f.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata"]))
            metas.append(meta)
            for key in [k[:-5] for k in d.files if k.endswith("_goal")]:
                rows.append(dict(task=meta["task"], option=key.rstrip("0123456789"),
                                 **measure(d[f"{key}_goal"], d[f"{key}_arm"], d[f"{key}_objects"])))
    return metas, rows


def by_task(rows, key, rng):
    tasks = sorted({r["task"] for r in rows})
    v = np.array([np.mean([r[key] for r in rows if r["task"] == t]) for t in tasks])
    draws = v[rng.integers(len(v), size=(5000, len(v)))].mean(1)
    return [float(v.mean()), *np.quantile(draws, [.025, .975]).tolist()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    metas, rows = load(args.input)
    reached = [m for m in metas if m["reached"]]
    ready = [m for m in reached if m["true_near"] and m["true_home"]]
    out = dict(runs=len(metas), reached=len(reached), done_with_arm_home=len(ready), tasks=len({m["task"] for m in ready}), options={})
    print({k: v for k, v in out.items() if k != "options"})
    for option in ("still", "same"):
        chosen = [r for r in rows if r["option"] == option]
        if chosen:
            out["options"][option] = {k: by_task(chosen, k, np.random.default_rng(0))
                                      for k in ("arm_moved", "object_moved", "ever_undone", "undone_at_end")}
            print(option, len(chosen), {k: [round(x, 3) for x in v] for k, v in out["options"][option].items()})
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
