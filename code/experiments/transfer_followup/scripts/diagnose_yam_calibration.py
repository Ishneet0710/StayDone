"""Apply thresholds fitted to time budgets on six separate YAM development seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_yam_stopping import HEADS, measure, select_stops


def calibrate(scores, steps, budget):
    # A decision changes only when the threshold crosses a recorded score.
    thresholds = [None, *np.unique(scores[:, :-1]).tolist()[::-1]]
    candidates = []
    for threshold in thresholds:
        chosen = select_stops(scores, threshold)
        mean = float(steps[chosen].mean())
        candidates.append((abs(mean - budget), -mean, threshold))
    # Within the same distance, prefer the later stop and then the highest threshold.
    _, _, threshold = min(candidates, key=lambda candidate: candidate[:2])
    return threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dev = json.loads(args.development.read_text())
    test = json.loads(args.test.read_text())
    steps = np.asarray(dev["checkpoints"])
    np.testing.assert_array_equal(steps, test["checkpoints"])
    overlapping_seeds = set(dev["seeds"]) & set(test["seeds"])
    if overlapping_seeds or dev["excluded_replay_seeds"] or test["excluded_replay_seeds"]:
        raise ValueError("Development and test seeds must be disjoint and fully replay-verified")

    rng = np.random.default_rng(20261211)
    test_holds = np.asarray(test["goal_after_hold"], dtype=bool)
    dev_holds = np.asarray(dev["goal_after_hold"], dtype=bool)
    output = {
        "scope": "Exploratory recalibration on six seeds from the target YAM task. No model refitting.",
        "rule": "Closest mean development stop to each budget, using no success labels. Ties prefer later stops and then higher thresholds.",
        "development_seeds": dev["seeds"],
        "test_seeds": test["seeds"],
        "deadline": test["methods"]["deadline"],
        "budgets": {},
    }
    names = (*HEADS, "robometer", "topreward")
    scores = {
        name: (np.asarray([row[name] for row in dev["scores"]]), np.asarray([row[name] for row in test["scores"]]))
        for name in names
    }
    for fraction in (0.60, 0.70, 0.80, 0.90):
        budget = float(steps[-1] * fraction)
        methods = {}
        for name, (scores_dev, scores_test) in scores.items():
            threshold = calibrate(scores_dev, steps, budget)
            dev_stop = select_stops(scores_dev, threshold)
            test_stop = select_stops(scores_test, threshold)
            row = measure(test_holds, steps, test_stop, rng)
            row.update(
                threshold=threshold,
                cutoff_disabled=threshold is None,
                development_mean_stop_steps=float(steps[dev_stop].mean()),
                development_holds=int(dev_holds[np.arange(len(dev_stop)), dev_stop].sum()),
                test_stop_steps=steps[test_stop].tolist(),
            )
            methods[name] = row
        output["budgets"][str(int(budget))] = methods
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
