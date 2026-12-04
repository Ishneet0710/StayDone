"""Fit matched verifier heads and measure their task-held-out accuracy."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def load_features(path):
    rows, features = [], []
    for episode in sorted(path.glob("*.npz")):
        with np.load(episode, allow_pickle=False) as data:
            rows.extend(json.loads(str(data["rows"])))
            features.append(data["features"])
    if not features:
        raise RuntimeError("No Robometer features have been scored")
    matrix = np.vstack(features)
    return rows, matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)


def fit_threshold(scores, y):
    if len(np.unique(y)) < 2:
        raise RuntimeError("Calibration requires both completion states")
    unique = np.unique(scores)
    thresholds = np.r_[np.nextafter(unique[0], -np.inf), (unique[1:] + unique[:-1]) / 2,
                       np.nextafter(unique[-1], np.inf)]
    return float(max(thresholds, key=lambda t: (accuracy(scores >= t, y), -abs(t - 0.5))))


def accuracy(pred, y):
    return float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2)


def metrics(scores, threshold, y, lost):
    pred = scores >= threshold
    return dict(
        n=len(y), positives=int(y.sum()), negatives=int((y == 0).sum()),
        balanced_accuracy=accuracy(pred, y) if len(np.unique(y)) == 2 else None,
        auroc=float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
        false_accepts=int((pred & (y == 0)).sum()), false_rejects=int((~pred & (y == 1)).sum()),
        undone=int(lost.sum()), false_accepts_on_undone=int((pred & lost).sum()),
    )


def paired_difference(reference_ok, continued_ok, task_ids):
    delta = continued_ok.astype(float) - reference_ok
    tasks = np.unique(task_ids)
    by_task = np.array([delta[task_ids == task].mean() for task in tasks])
    rng = np.random.default_rng(214)
    resamples = rng.choice(by_task, size=(20_000, len(tasks)), replace=True).mean(axis=1)
    return dict(
        task_count=len(tasks), accuracy_change_points=100 * by_task.mean(),
        interval_95_points=(100 * np.percentile(resamples, [2.5, 97.5])).tolist(),
        corrected=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
    )


def evaluate_holds(rows, predictions, cal, test, horizon, lost):
    checkpoints = (260, 390, 520)
    eligible = cal | test
    if not all(str(r["step"]) in r.get("hold_success", {}) for i, r in enumerate(rows) if eligible[i]):
        raise RuntimeError("Missing replayed hold outcomes in the calibration or test split")
    after_hold = np.array([
        bool(r.get("hold_success", {}).get(str(r["step"]), False)) for r in rows
    ])
    at_stop = test & horizon
    cal_at_stop = cal & horizon
    if not np.any(cal_at_stop & after_hold):
        raise RuntimeError("No calibration attempt holds the goal after the 520-step stop")
    grouped = {}
    for i in np.flatnonzero(test):
        row = rows[i]
        grouped.setdefault((row["task_id"], row["attempt"]), {})[row["step"]] = i
    if any(sorted(g) != list(checkpoints) for g in grouped.values()):
        raise RuntimeError("Missing candidate stop for at least one test episode")
    episodes = sorted(grouped)
    choices = np.array([[grouped[key][stop] for stop in checkpoints] for key in episodes])
    task_ids = np.array([key[0] for key in episodes])
    timer = after_hold[choices[:, -1]]
    report = {"target_calibration_accept_rate": 0.85, "fixed_stop": {},
              "controller": {"timer_520": {"n": len(episodes), "successful": int(timer.sum())}},
              "paired_controller": {}, "paired_fixed_stop": {}}
    controller_success = {"timer_520": timer}
    fixed_correct = {}
    for name, scores in predictions.items():
        positive = np.sort(scores[cal_at_stop & after_hold])[::-1]
        target = int(np.ceil(0.85 * len(positive)))
        threshold = float(positive[target - 1])
        fixed_accept = scores >= threshold
        fixed_correct[name] = fixed_accept[at_stop] == after_hold[at_stop]
        report["fixed_stop"][name] = dict(
            threshold=threshold, calibration_positives=len(positive),
            calibration_true_acceptance=float((positive >= threshold).mean()),
            **metrics(scores[at_stop], threshold, after_hold[at_stop], (lost & ~after_hold)[at_stop]),
        )
        chosen = np.where(fixed_accept[choices], np.arange(len(checkpoints)), len(checkpoints) - 1).min(axis=1)
        actual = choices[np.arange(len(choices)), chosen]
        success = after_hold[actual]
        controller_success[name] = success
        report["controller"][name] = dict(
            n=len(episodes), successful=int(success.sum()),
            stopped_early=int((chosen < len(checkpoints) - 1).sum()),
            mean_stop=float(np.mean(np.asarray(checkpoints)[chosen])),
        )
    fixed_ids = np.array([r["task_id"] for r in rows])[at_stop]
    for ref in ("robometer", "narrow_continued", "broad_cut"):
        report["paired_fixed_stop"][ref] = paired_difference(fixed_correct[ref], fixed_correct["broad_continued"], fixed_ids)
    for ref in ("timer_520", "robometer", "narrow_continued", "broad_cut"):
        report["paired_controller"][ref] = paired_difference(controller_success[ref], controller_success["broad_continued"], task_ids)
    return report


def evaluate(rows, x):
    y = np.array([r["y"] for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    cal = np.array([r["split"] == "calibration" for r in rows])
    test = np.array([r["split"] == "test" for r in rows])
    horizon = np.array([r["step"] == 520 for r in rows])
    lost = (y == 0) & np.array([r["reached_before"] for r in rows])
    if not cal.any() or not test.any():
        raise RuntimeError("Missing calibration or test features")
    suite = np.array([r["suite"] for r in rows])
    variant = np.array([r["variant"] for r in rows])
    narrow = train & (suite == "libero_spatial") & (variant == "continued")
    cut = train & (variant == "cut")
    broad = train & (variant == "continued")
    anchor = lambda r: (r["suite"], r["task_id"], r["attempt"], r["y"])
    keys = [anchor(r) for r in rows]
    cut_lookup = {keys[i]: i for i in np.flatnonzero(cut)}
    broad &= np.array([k in cut_lookup for k in keys])
    budget = min(int((mask & (y == label)).sum()) for mask in (narrow, broad) for label in (0, 1))
    if budget < 2:
        raise RuntimeError("Need at least two examples per class in all verifier conditions")
    rng = np.random.default_rng(214)
    predictions = {"robometer": np.array([r["baseline"] for r in rows])}
    train_tasks = {}
    samples = {}
    for name, mask in (("narrow_continued", narrow), ("broad_continued", broad)):
        samples[name] = np.concatenate([
            rng.choice(np.flatnonzero(mask & (y == label)), budget, replace=False) for label in (0, 1)
        ])
    samples["broad_cut"] = np.array([cut_lookup[keys[i]] for i in samples["broad_continued"]])
    for name, selected in samples.items():
        train_tasks[name] = len({(rows[i]["suite"], rows[i]["task_id"]) for i in selected})
        model = LogisticRegression(C=10, max_iter=200)
        model.fit(x[selected], y[selected])
        predictions[name] = model.predict_proba(x)[:, 1]
    out = dict(frames_per_class=budget, training_tasks=train_tasks,
               sample_counts=Counter(r["split"] for r in rows), models={})
    correct = {}
    for name, scores in predictions.items():
        threshold = fit_threshold(scores[cal], y[cal])
        correct[name] = (scores >= threshold) == y
        out["models"][name] = {"threshold": threshold}
        for subset, mask in {"checkpoints": test, "horizon": test & horizon}.items():
            out["models"][name][subset] = metrics(scores[mask], threshold, y[mask], lost[mask])
    at_stop = test & horizon
    task_ids = np.array([r["task_id"] for r in rows])
    out["paired_horizon_accuracy"] = {
        f"broad_continued_vs_{reference}": paired_difference(
            correct[reference][at_stop], correct["broad_continued"][at_stop], task_ids[at_stop]
        ) for reference in ("broad_cut", "narrow_continued", "robometer")
    }
    out["paired_test_predictions"] = [
        {
            "task_id": rows[i]["task_id"], "attempt": rows[i]["attempt"], "step": rows[i]["step"],
            "goal_holds": bool(y[i]), "previously_reached": bool(rows[i]["reached_before"]),
            "success_after_100_step_hold": rows[i].get("hold_success", {}).get(str(rows[i]["step"])),
            "scores": {name: float(scores[i]) for name, scores in predictions.items()},
        } for i in np.flatnonzero(test)
    ]
    if any(r.get("hold_success") for r in rows):
        out["hold_evaluation"] = evaluate_holds(rows, predictions, cal, test, horizon, lost)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = evaluate(*load_features(args.input))
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
