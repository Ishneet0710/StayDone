"""Test the locked mixed-data heads on the saved LIBERO stop-and-hold outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

from analyze_maniskill import NAMES
from analyze_transfer import ROOT, STEPS, calibrate_stop, episode_arrays, original, outcome, paired_interval


COUNTS = (18, 84, 98)
TARGET = 442
REFERENCES = ("libero_continued", "mixed_cut", "robometer")


def assign_at_fixed_counts(scores, holds, tie_ranks):
    wins = np.zeros(len(holds))
    for tie in tie_ranks:
        available = np.arange(len(holds))
        outcomes = np.zeros(len(holds), dtype=bool)
        for time, count in enumerate(COUNTS[:-1]):
            ordered = available[np.lexsort((tie[time, available], -scores[available, time]))]
            stopped, available = ordered[:count], ordered[count:]
            outcomes[stopped] = holds[stopped, time]
        outcomes[available] = holds[available, -1]
        wins += outcomes
    return wins / len(tie_ranks)


def fixed_counts(predictions, holds, tasks):
    rng = np.random.default_rng(321)
    draws = rng.random((400, len(COUNTS) - 1, len(holds)))
    achieved = {name: assign_at_fixed_counts(score, holds, draws) for name, score in predictions.items()}
    achieved["random_timer_matched_counts"] = holds @ (np.array(COUNTS) / sum(COUNTS))
    slots = np.repeat(np.arange(len(COUNTS)), COUNTS)
    episodes, positions = linear_sum_assignment(1 - holds[:, slots].astype(int))
    upper = holds[episodes, slots[positions]]
    return {
        "counts_by_step": dict(zip(map(str, STEPS), COUNTS)),
        "shared_mean_stop": float(STEPS @ COUNTS / sum(COUNTS)),
        "hold_success": {name: float(x.mean()) for name, x in achieved.items()},
        "hindsight_upper_bound": float(upper.mean()),
        "mixed_continued_minus_reference": {
            name: paired_interval(achieved["mixed_continued"] - reference, tasks)
            for name, reference in achieved.items() if name != "mixed_continued"
        },
    }


def calibrated_policy(predictions, cal, test, holds, tasks):
    results = {}
    for name, scores in predictions.items():
        fit = calibrate_stop(scores[cal], TARGET)
        steps, held = outcome(scores[test], holds, fit)
        mean = steps.mean()
        right = min(len(STEPS) - 1, np.searchsorted(STEPS, mean, side="right"))
        left = right - 1
        fraction = (mean - STEPS[left]) / (STEPS[right] - STEPS[left])
        matched_timer = (1 - fraction) * holds[:, left] + fraction * holds[:, right]
        results[name] = {
            "mean_stop": float(mean),
            "hold_success": float(held.mean()),
            "timer_at_same_test_mean_stop": float(matched_timer.mean()),
            "delta_vs_same_mean_timer": paired_interval(held - matched_timer, tasks),
            "threshold_mixture": [[float(threshold) if np.isfinite(threshold) else None, float(weight)]
                                  for threshold, weight in fit],
        }
    return {"calibration_target_steps": TARGET, "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    weights = ROOT / "maniskill_locked_heads.npz"
    with np.load(weights, allow_pickle=False) as data:
        coef = data["weights"]
    rows, x = original.load_features(ROOT / "features")
    calibration, _, _ = episode_arrays(rows, "calibration")
    test, holds, tasks = episode_arrays(rows, "test")
    assert calibration.shape == (80, 3) and test.shape == (200, 3)
    assert len(np.unique(tasks)) == 10 and len(holds) == sum(COUNTS)
    assert not np.intersect1d(calibration, test).size
    probabilities = expit(x @ coef[:, 1:].T + coef[:, 0])
    predictions = dict(zip(NAMES, probabilities.T))
    predictions["robometer"] = np.array([r["baseline"] for r in rows])
    conditional = fixed_counts({n: p[test] for n, p in predictions.items()}, holds, tasks)
    report = {
        "scope": "Retrospective evaluation on the already analyzed LIBERO-10 rollouts. All heads were locked before the preceding ManiSkill evaluation. The source-calibrated policies act sequentially on each rollout. The exact stop-count result allocates stops among the batch using only current scores and a fixed schedule; its hindsight ceiling is calculated using all simulator hold labels. This is a cached-checkpoint evaluation.",
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "test_rollouts": len(test),
        "test_tasks": len(np.unique(tasks)),
        "calibration_rollouts": len(calibration),
        "always_wait_until_520_hold_success": float(holds[:, -1].mean()),
        "source_calibrated_policy": calibrated_policy(predictions, calibration, test, holds, tasks),
        "matched_stop_counts": conditional,
    }
    assert all(name in conditional["mixed_continued_minus_reference"] for name in REFERENCES)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
