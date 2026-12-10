"""Fit matched frozen-feature heads to current and 100-step hold labels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from analyze_transfer import original, paired_interval


SPLITS = ("train", "calibration", "test")


def load_experiment(path):
    rows, features = original.load_features(path)
    if len(rows) != len(features) or not np.isfinite(features).all():
        raise ValueError("Expected one finite feature vector per checkpoint")
    episode_rows = defaultdict(dict)
    task_splits = {}
    for index, row in enumerate(rows):
        task = (row["suite"], row["task_id"])
        split = row["split"]
        if split not in SPLITS or task_splits.setdefault(task, split) != split:
            raise ValueError(f"Invalid or overlapping task split for {task}")
        step = int(row["step"])
        episode = episode_rows[(split, *task, row["attempt"])]
        if step < 1 or step in episode:
            raise ValueError(f"Invalid or duplicate checkpoint at step {step} for {task}")
        if row["y"] not in (0, 1) or row["hold_success"].get(str(step)) not in (0, 1):
            raise ValueError(f"Missing binary current or hold label at step {step} for {task}")
        if not 0.0 <= row["baseline"] <= 1.0:
            raise ValueError(f"Invalid frozen score at step {step} for {task}")
        episode[step] = index

    splits = {split: [] for split in SPLITS}
    for (split, suite, task_id, _), episode in sorted(episode_rows.items()):
        if len(episode) < 2:
            raise ValueError("Each rollout requires at least two checkpoints")
        ids = np.array([episode[s] for s in sorted(episode)])
        task = json.dumps([suite, task_id], separators=(",", ":"))
        splits[split].append((task, ids))
    if any(not episodes for episodes in splits.values()):
        raise ValueError("Expected separate training, calibration and test tasks")
    return rows, features, splits


def stop(scores, rows, episodes, threshold):
    picked = []
    for _, ids in episodes:
        accepts = np.flatnonzero(scores[ids] >= threshold)
        picked.append(ids[accepts[0]] if accepts.size else ids[-1])
    steps = np.array([rows[i]["step"] for i in picked])
    success = np.array([rows[i]["hold_success"][str(rows[i]["step"])] for i in picked], dtype=int)
    return steps, success, picked


def calibrate(scores, rows, episodes, target_fraction):
    candidates = sorted({float(scores[i]) for _, ids in episodes for i in ids[:-1]})
    deadlines = np.array([rows[ids[-1]]["step"] for _, ids in episodes])
    starts = np.array([rows[ids[0]]["step"] for _, ids in episodes])
    if not (starts / deadlines).mean() <= target_fraction <= 1.0:
        raise ValueError("Target fraction lies outside the source checkpoint range")
    best = None
    for threshold in [*candidates, np.inf]:
        steps, _, _ = stop(scores, rows, episodes, threshold)
        fraction = float((steps / deadlines).mean())
        candidate = (abs(fraction - target_fraction), -fraction, threshold)
        if best is None or candidate < best:
            best = candidate
    _, negative_fraction, threshold = best
    return threshold, -negative_fraction


def run(path, output, target_fraction):
    rows, features, splits = load_experiment(path)
    train = np.concatenate([ids for _, ids in splits["train"]])
    current = np.array([row["y"] for row in rows], dtype=int)
    holds = np.array([row["hold_success"][str(row["step"])] for row in rows], dtype=int)
    scores = {"robometer": np.array([row["baseline"] for row in rows])}
    for name, labels in (("goal_now", current), ("goal_after_hold", holds)):
        if np.unique(labels[train]).size != 2:
            raise ValueError(f"Training labels for {name} must contain both outcomes")
        head = LogisticRegression(C=10, max_iter=200).fit(features[train], labels[train])
        scores[name] = head.predict_proba(features)[:, 1]

    calibration, test = splits["calibration"], splits["test"]
    task_ids = np.array([task for task, _ in test])
    deadlines, timer, _ = stop(scores["robometer"], rows, test, np.inf)
    report = {
        "requested_calibration_stop_fraction_of_deadline": target_fraction,
        "rollouts": {split: len(episodes) for split, episodes in splits.items()},
        "task_counts": {split: len({task for task, _ in episodes}) for split, episodes in splits.items()},
        "training_checkpoints": int(train.size),
        "training_label_disagreements": int(np.sum(current[train] != holds[train])),
        "test": {"deadline_timer": {"mean_steps": float(deadlines.mean()), "hold_success": float(timer.mean())}},
    }
    outcomes = {"deadline_timer": (deadlines, timer)}
    for name, predictions in scores.items():
        threshold, fraction = calibrate(predictions, rows, calibration, target_fraction)
        steps, success, picks = stop(predictions, rows, test, threshold)
        started_early = steps < deadlines
        outcomes[name] = steps, success
        test_ids = np.concatenate([ids for _, ids in test])
        report["test"][name] = {
            "threshold": float(threshold) if np.isfinite(threshold) else None,
            "calibration_stop_fraction": fraction,
            "mean_steps": float(steps.mean()),
            "hold_success": float(success.mean()),
            "early_stops": int(started_early.sum()),
            "early_stop_failures": int(np.sum(started_early & (success == 0))),
            "test_checkpoint_metrics_for_hold": original.metrics(
                predictions[test_ids], threshold, holds[test_ids],
                ((current == 1) & (holds == 0))[test_ids],
            ),
            "hold_label_reversals_at_selected_stops": int(np.sum(current[picks] != success)),
        }
    steps, success = outcomes["goal_after_hold"]
    report["paired_after_hold_minus_reference"] = {
        name: {"hold_success": paired_interval(success - reference_success, task_ids),
               "mean_steps": paired_interval(steps - reference_steps, task_ids)}
        for name, (reference_steps, reference_success) in outcomes.items()
        if name != "goal_after_hold"
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-fraction", type=float, default=0.85)
    args = parser.parse_args()
    run(args.features, args.output, args.target_fraction)
