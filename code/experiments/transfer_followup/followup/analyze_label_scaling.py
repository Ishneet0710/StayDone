"""Measure label-count scaling with fixed task breadth and matched episodes."""

import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from analyze_transfer import ROOT, episode_arrays, original, paired_interval


COUNTS_PER_TASK_LABEL = (1, 2, 4, 8, 12, 19)
SEEDS = range(2027, 2057)
MODELS = ("continued", "cut")


def main():
    rows, features = original.load_features(ROOT / "features")
    key = lambda row: (row["suite"], row["task_id"], row["attempt"], row["y"])
    lookup = {key(row): i for i, row in enumerate(rows)
              if row["split"] == "train" and row["variant"] == "cut"}
    pairs = defaultdict(list)
    for i, row in enumerate(rows):
        if row["split"] == "train" and row["variant"] == "continued" and key(row) in lookup:
            pairs[row["suite"], row["task_id"], row["y"]].append((i, lookup[key(row)]))
    groups = [np.asarray(pairs[group]) for group in sorted(pairs)]
    assert len(groups) == 40 and min(map(len, groups)) >= max(COUNTS_PER_TASK_LABEL)
    test_idx, _, task_ids = episode_arrays(rows, "test")
    cal_idx, _, _ = episode_arrays(rows, "calibration")
    test_idx, cal_idx = test_idx[:, -1], cal_idx.ravel()
    y = np.array([row["y"] for row in rows])
    y_test = y[test_idx]
    assert len(y_test) == 200 and len(np.unique(task_ids)) == 10
    task_indices = {int(task): np.flatnonzero(task_ids == task) for task in np.unique(task_ids)}
    both_classes = {task: i for task, i in task_indices.items() if np.unique(y_test[i]).size == 2}
    rng = np.random.default_rng(214)
    sampled_tasks = rng.integers(0, len(both_classes), size=(20_000, len(both_classes)))
    results = {str(20 * n): [] for n in COUNTS_PER_TASK_LABEL}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        permuted = [rng.permutation(group) for group in groups]
        for count in COUNTS_PER_TASK_LABEL:
            selected_pairs = np.vstack([group[:count] for group in permuted])
            assert np.array_equal(y[selected_pairs[:, 0]], y[selected_pairs[:, 1]])
            trial = {"seed": seed}
            for name, selected in zip(MODELS, selected_pairs.T):
                fit = LogisticRegression(C=10, max_iter=200).fit(features[selected], y[selected])
                threshold = original.fit_threshold(fit.predict_proba(features[cal_idx])[:, 1], y[cal_idx])
                pred = fit.predict_proba(features[test_idx])[:, 1]
                trial[name] = {
                    "pooled_auroc": roc_auc_score(y_test, pred),
                    "task_aurocs": [roc_auc_score(y_test[i], pred[i]) for i in both_classes.values()],
                    "balanced_accuracy": original.accuracy(pred >= threshold, y_test),
                }
            results[str(20 * count)].append(trial)
    def by_task(trials, name):
        return np.array([trial[name]["task_aurocs"] for trial in trials]).mean(axis=0)

    def interval(delta):
        return {
            "mean": float(delta.mean()),
            "task_cluster_bootstrap_95": np.percentile(delta[sampled_tasks].mean(axis=1), [2.5, 97.5]).tolist(),
        }

    report = {}
    for size, trials in results.items():
        report[size] = {
            name: {
                "task_macro_auroc": float(by_task(trials, name).mean()),
                "pooled_auroc": float(np.mean([trial[name]["pooled_auroc"] for trial in trials])),
                "balanced_accuracy": float(np.mean([trial[name]["balanced_accuracy"] for trial in trials])),
                "delta_task_macro_auroc_vs_20_per_class": interval(
                    by_task(trials, name) - by_task(results["20"], name)
                ),
            }
            for name in MODELS
        }
        report[size]["continued_minus_cut_task_macro_auroc"] = interval(
            by_task(trials, "continued") - by_task(trials, "cut")
        )
    output = {
        "scope": "Exploratory frozen Robometer-4B head scaling at fixed 20 training tasks. Matched pairs share task, episode and class. Each seed draws nested, balanced frame subsets. Training uses no labels from LIBERO-10. Intervals resample held-out tasks with both classes at step 520, using paired AUROC differences averaged over the thirty draws and conditional on the cached embeddings. The pooled AUROC includes all ten tasks.",
        "test_rollouts": len(test_idx),
        "test_fixed_step": 520,
        "test_task_order_for_macro_auc": list(both_classes),
        "test_deadline_state_counts": {task: [int((y_test[idx] == label).sum()) for label in (0, 1)]
                                       for task, idx in task_indices.items()},
        "number_of_training_tasks": len(groups) // 2,
        "number_of_subsets": len(SEEDS),
        "by_label_count_per_class": report,
        "subset_trials": results,
    }
    (ROOT.parent / "StayDone_Label_Count_Scaling.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
