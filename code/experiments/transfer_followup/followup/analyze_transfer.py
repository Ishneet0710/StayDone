"""Audit stop thresholds and training-task breadth using cached StayDone features."""

import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "pilot"))
import evaluate as original


STEPS = np.array([260, 390, 520])
TARGETS = (390, 442, 480)
NAMES = ("broad_continued", "broad_cut", "narrow_continued", "robometer")
SEEDS = 30
FRAMES_PER_CLASS = 64


def episode_arrays(rows, split):
    grouped = defaultdict(dict)
    for i, row in enumerate(rows):
        if row["split"] == split:
            grouped[(row["task_id"], row["attempt"])][row["step"]] = i
    assert all(sorted(checks) == list(STEPS) for checks in grouped.values())
    keys = sorted(grouped)
    indices = np.array([[grouped[key][step] for step in STEPS] for key in keys])
    holds = np.array([[rows[i]["hold_success"][str(step)] for i, step in zip(episode, STEPS)]
                      for episode in indices], dtype=bool)
    return indices, holds, np.array([key[0] for key in keys])


def threshold_policy(scores, threshold):
    accepted = scores >= threshold
    return np.where(accepted.any(axis=-1), accepted.argmax(axis=-1), len(STEPS) - 1)


def calibrate_stop(scores, target):
    # Only the timing target and scores from disjoint calibration tasks enter this fit.
    thresholds = np.r_[np.unique(scores[:, :2]), np.inf]
    chosen = threshold_policy(scores[None, :, :], thresholds[:, None, None])
    average = STEPS[chosen].mean(axis=1)
    assert np.all(np.diff(average) >= 0)
    upper = int(np.searchsorted(average, target, side="left"))
    if average[upper] == target:
        return [(thresholds[upper], 1.)]
    lower = upper - 1
    fraction = (target - average[lower]) / (average[upper] - average[lower])
    return [(thresholds[lower], 1. - fraction), (thresholds[upper], fraction)]


def outcome(scores, holds, mixture):
    selected_steps, success = np.zeros(len(scores)), np.zeros(len(scores))
    for threshold, weight in mixture:
        chosen = threshold_policy(scores, threshold)
        selected_steps += weight * STEPS[chosen]
        success += weight * holds[np.arange(len(scores)), chosen]
    return selected_steps, success


def paired_interval(values, task):
    by_task = np.array([values[task == t].mean() for t in np.unique(task)])
    rng = np.random.default_rng(214)
    draws = rng.choice(by_task, size=(20_000, len(by_task)), replace=True).mean(axis=1)
    return {"mean": float(by_task.mean()), "interval_95": np.percentile(draws, [2.5, 97.5]).tolist()}


def stopping_comparison(predictions, cal, test):
    ci, _, _ = cal
    ti, holds, task = test
    report = {}
    for target in TARGETS:
        entries = {}
        outcomes = {}
        for name in NAMES:
            scores = predictions[name]
            fit = calibrate_stop(scores[ci], target)
            calibrated_time = sum(weight * STEPS[threshold_policy(scores[ci], threshold)].mean()
                                  for threshold, weight in fit)
            assert abs(calibrated_time - target) < 1e-8
            steps, success = outcome(scores[ti], holds, fit)
            # A score-free timer can use the same observed mean by mixing adjacent checkpoints.
            # Its resulting success is a descriptive speed control on the test split.
            upper = min(len(STEPS) - 1, np.searchsorted(STEPS, steps.mean(), side="left"))
            if upper == 0:
                timer_success = holds[:, 0].astype(float)
            else:
                lower = upper - 1
                w = (steps.mean() - STEPS[lower]) / (STEPS[upper] - STEPS[lower])
                timer_success = (1. - w) * holds[:, lower] + w * holds[:, upper]
            entries[name] = {"calibration_mean_steps": calibrated_time, "test_mean_steps": float(steps.mean()),
                             "test_hold_success": float(success.mean()),
                             "timer_mixed_to_same_test_mean_hold_success": float(timer_success.mean()),
                             "hold_success_vs_same_mean_timer": paired_interval(success - timer_success, task),
                             "threshold_mixture": [[None if np.isinf(threshold) else float(threshold),
                                                    float(weight)] for threshold, weight in fit]}
            outcomes[name] = (steps, success)
        broad_steps, broad_success = outcomes["broad_continued"]
        report[str(target)] = {"models": entries, "continued_minus_reference": {
            name: {"steps": paired_interval(broad_steps - steps, task),
                   "hold_success": paired_interval(broad_success - success, task)}
            for name, (steps, success) in outcomes.items() if name != "broad_continued"}}
    return report


def fixed_batch_stop_counts(predictions, test, threshold):
    ti, holds, task = test
    observed = threshold_policy(predictions["broad_continued"][ti], threshold)
    counts = np.bincount(observed, minlength=len(STEPS))
    assert tuple(counts) == (18, 84, 98)
    rng = np.random.default_rng(321)
    tie_ranks = rng.random((400, len(STEPS) - 1, len(ti)))
    results = {}
    summary = {}
    for name in NAMES:
        scores = predictions[name][ti]
        expected = np.zeros(len(ti))
        for rep in tie_ranks:
            available = np.arange(len(ti))
            outcome = np.empty(len(ti), dtype=bool)
            for j, count in enumerate(counts[:-1]):
                ranked = available[np.lexsort((rep[j, available], -scores[available, j]))]
                stopped, available = ranked[:count], ranked[count:]
                outcome[stopped] = holds[stopped, j]
            outcome[available] = holds[available, -1]
            expected += outcome
        results[name] = expected / len(tie_ranks)
        summary[name] = float(results[name].mean())
    results["score_free_random_timer"] = holds @ (counts / counts.sum())
    summary["score_free_random_timer"] = float(results["score_free_random_timer"].mean())
    return {"scope": "Offline batch-ranking diagnostic. At each checkpoint each model stops the prescribed number of episodes with highest scores among episodes still running. Counts are taken from the original broad-continued controller. Ties are averaged over 400 shared random orderings. Hold outcomes are used only in scoring. The paired interval resamples task outcomes conditional on the batch assignments.",
            "counts_by_step": {str(step): int(count) for step, count in zip(STEPS, counts)},
            "mean_steps": float(STEPS @ counts / counts.sum()),
            "hold_success": summary,
            "broad_continued_minus_reference": {name: paired_interval(results["broad_continued"] - v, task)
                                                 for name, v in results.items() if name != "broad_continued"}}


def breadth_curve(rows, features, cal, test):
    lookup = {(r["suite"], r["task_id"], r["attempt"], r["y"]): i
              for i, r in enumerate(rows) if r["split"] == "train" and r["variant"] == "cut"}
    continued = defaultdict(list)
    for i, r in enumerate(rows):
        key = (r["suite"], r["task_id"], r["attempt"], r["y"])
        if r["split"] == "train" and r["variant"] == "continued" and key in lookup:
            continued[(key[0], key[1], key[3])].append((i, lookup[key]))

    ci, _, _ = cal
    ti, holds, _ = test
    y = np.array([r["y"] for r in rows])
    summary = {}
    for count in (4, 8, 12, 16, 20):
        results = []
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed + 5232)
            sampled = [(suite, task) for suite in ("libero_object", "libero_spatial")
                       for task in rng.permutation(10)[:count // 2]]
            pairs = []
            for label in (0, 1):
                # Give each selected task its share first, then balance indivisible remainders.
                base_count, extra = divmod(FRAMES_PER_CLASS, count)
                extra_tasks = set(rng.permutation(count)[:extra])
                for j, (suite, task) in enumerate(sampled):
                    pool = np.array(continued[suite, task, label])
                    pairs.extend(pool[rng.choice(len(pool), base_count + (j in extra_tasks), replace=False)])
            pairs = np.array(pairs)
            assert pairs.shape == (2 * FRAMES_PER_CLASS, 2) and np.all(y[pairs[:, 0]] == y[pairs[:, 1]])
            run = {"seed": seed + 5232}
            for name, selected in zip(("continued", "cut"), pairs.T):
                assert len({(rows[i]["suite"], rows[i]["task_id"]) for i in selected}) == count
                fit = LogisticRegression(C=10, max_iter=200).fit(features[selected], y[selected])
                ps = fit.predict_proba(features)[:, 1]
                mix = calibrate_stop(ps[ci], 442)
                elapsed, success = outcome(ps[ti], holds, mix)
                run[name] = {"auroc": float(roc_auc_score(y[ti[:, -1]], ps[ti[:, -1]])),
                             "hold_success": float(success.mean()), "test_mean_steps": float(elapsed.mean())}
            results.append(run)
        summary[str(count)] = {"mean_over_subsets": {
            name: {metric: float(np.mean([run[name][metric] for run in results]))
                   for metric in ("auroc", "hold_success", "test_mean_steps")}
            for name in ("continued", "cut")}, "runs": results}
    return summary


def main():
    rows, features = original.load_features(ROOT / "features")
    cal, test = (episode_arrays(rows, split) for split in ("calibration", "test"))
    assert len(cal[0]) == 80 and len(test[0]) == 200
    assert len(np.unique(cal[2])) == 4 and len(np.unique(test[2])) == 10
    captured = {}
    evaluate_holds = original.evaluate_holds

    def capture(rows, predictions, cal, test, horizon, lost):
        captured.update(predictions)
        return evaluate_holds(rows, predictions, cal, test, horizon, lost)

    original.evaluate_holds = capture
    try:
        reconstructed = original.evaluate(rows, features)
    finally:
        original.evaluate_holds = evaluate_holds

    saved = json.loads(Path(sys.argv[1]).read_text())
    assert reconstructed["sample_counts"] == saved["sample_counts"]
    assert reconstructed["training_tasks"] == saved["training_tasks"]
    observed = {(r["task_id"], r["attempt"], r["step"]): r for r in saved["paired_test_predictions"]}
    score_max_abs_error = {}
    for name in NAMES:
        test_scores = reconstructed["paired_test_predictions"]
        score_max_abs_error[name] = max(abs(r["scores"][name] - observed[r["task_id"], r["attempt"], r["step"]]["scores"][name])
                                         for r in test_scores)
    assert max(score_max_abs_error.values()) < 1e-3

    report = {"evaluation_scope": "Exploratory reanalysis of existing features and simulation holds. Thresholds target a mean stop using scores from four disjoint calibration tasks. The target suite is the previously evaluated LIBERO-10 split.",
              "calibration_rollouts": 80, "test_rollouts": 200, "test_tasks": 10,
              "score_reconstruction_max_error": score_max_abs_error,
              "number_of_frames_per_class_in_breadth_sweep": FRAMES_PER_CLASS,
              "breadth_sweep_subsets_per_size": SEEDS,
              "calibration_target_steps": stopping_comparison(captured, cal, test),
              "fixed_batch_stop_counts": fixed_batch_stop_counts(captured, test,
                  saved["hold_evaluation"]["fixed_stop"]["broad_continued"]["threshold"]),
              "breadth_sweep": breadth_curve(rows, features, cal, test)}
    (ROOT / "StayDone_Transfer_Followup.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
