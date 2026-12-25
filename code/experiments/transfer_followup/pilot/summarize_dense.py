"""Compare fixed stopping times with a perfect stop on rollouts from collect_dense.py. Needs no GPU."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def summarize(tasks):
    """tasks maps a name to a (rollouts, stops) array of held outcomes. All stops share one grid."""
    held = np.concatenate(list(tasks.values()))
    generic = int(held.mean(0).argmax())
    per_task = {name: int(h.mean(0).argmax()) for name, h in tasks.items()}
    return dict(
        rollouts=len(held), success_by_stop_index=held.mean(0).round(4).tolist(), generic_stop_index=generic,
        run_to_the_end=float(held[:, -1].mean()), best_generic_timer=float(held[:, generic].mean()),
        best_per_task_timer=float(sum(h[:, per_task[n]].sum() for n, h in tasks.items()) / len(held)),
        perfect_stop=float(held.any(1).mean()),
        tasks={n: dict(rollouts=len(h), best_stop_index=per_task[n], best_timer=float(h[:, per_task[n]].mean()),
                       at_generic_timer=float(h[:, generic].mean()), at_the_end=float(h[:, -1].mean()),
                       perfect_stop=float(h.any(1).mean())) for n, h in tasks.items()})


def load(root):
    tasks, grid, disagree, checks = defaultdict(list), None, 0, 0
    for path in sorted(root.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            meta, steps = json.loads(str(data["metadata"])), data["hold_steps"].tolist()
            held, now = data["hold_traces"][:, -1].astype(bool), data["trace"][data["hold_steps"] - 1].astype(bool)
        if grid is None:
            grid = steps
        if steps != grid:
            raise ValueError(f"Different stops in {path}")
        tasks[f"{meta['suite']}/{meta['task_id']:02d} {meta['instruction']}"].append(held)
        disagree += int((held != now).sum())
        checks += len(steps)
    if not tasks:
        raise ValueError(f"No rollouts in {root}")
    return {k: np.array(v) for k, v in tasks.items()}, grid, disagree, checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outcomes, stops, changed, total = load(args.input)
    report = dict(stops=stops, hold_changed_the_outcome=changed, checks=total, **summarize(outcomes))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
