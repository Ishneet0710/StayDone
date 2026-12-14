"""Fit the matched RoboEval training ablation and evaluate a fixed-timer retry rule."""

import argparse
import csv
from dataclasses import dataclass
from itertools import permutations
import json
from pathlib import Path

import numpy as np


ORDERS = np.array(list(permutations(range(3))))
ARMS = ("pre_success", "undo_negatives")
FIT_SEEDS = (0, 1, 2)


def matched_indices(trace, ticks, rng):
    done = trace[ticks - 1]
    reached = np.logical_or.accumulate(trace)[ticks - 1]
    positive = rng.permutation(np.flatnonzero(done))[:4]
    pre = rng.permutation(np.flatnonzero(~reached))
    undone = rng.permutation(np.flatnonzero(reached & ~done))
    replaced = min(4, len(pre), len(undone))
    shared = pre[replaced:8]
    control = np.concatenate((positive, shared, pre[:replaced]))
    treatment = np.concatenate((positive, shared, undone[:replaced]))
    labels = np.concatenate((np.ones(len(positive)), np.zeros(len(shared) + replaced)))
    return control, treatment, labels, replaced


def load_training(roots):
    rng = np.random.default_rng(20261213)
    inputs = {arm: [] for arm in ARMS}
    labels, task_ids, selections = [], [], []
    for task_id, (family, root) in enumerate(roots.items()):
        train = root / "train"
        for path in sorted((train / "dino").glob("*.npz")):
            with np.load(train / "trace" / path.name, allow_pickle=False) as trace_file:
                trace = trace_file["succ"].astype(bool)
            with np.load(path, allow_pickle=False) as data:
                ticks, features = data["idx"], data["feat"]
            if np.any(ticks < 1) or np.any(ticks > len(trace)):
                raise ValueError(f"Frame indices fall outside the trace for {path}")
            pre, undo, y, replaced = matched_indices(trace, ticks, rng)
            inputs["pre_success"].append(features[pre])
            inputs["undo_negatives"].append(features[undo])
            labels.append(y)
            task_ids.extend([task_id] * len(y))
            selections.append({"tag": path.stem, "family": family, "labels": y.astype(int).tolist(),
                               "pre_success_ticks": ticks[pre].tolist(), "undo_negative_ticks": ticks[undo].tolist(),
                               "replaced_negatives": replaced})
    y = np.concatenate(labels).astype(np.float32)
    if len(np.unique(y)) != 2 or not any(item["replaced_negatives"] for item in selections):
        raise ValueError("Training needs both labels and at least one naturally undone negative")
    return {arm: np.concatenate(pieces) for arm, pieces in inputs.items()}, y, np.array(task_ids), selections


@dataclass
class Evaluation:
    inputs: np.ndarray
    labels: np.ndarray
    forced: np.ndarray
    tasks: np.ndarray
    timers: np.ndarray
    history: np.ndarray
    tags: list
    exclusions: list


def load_evaluation(roots, split):
    inputs, labels, forced, tasks, timers, history, tags, exclusions = ([] for _ in range(8))
    for task_id, (family, root) in enumerate(roots.items()):
        run = root / split
        by_scene = {}
        for line in (run / "verified_holds.jsonl").read_text().splitlines():
            row = json.loads(line)
            scene, attempt = row["tag"].rsplit("_r", 1)
            attempts = by_scene.setdefault(scene, {})
            if attempt in attempts:
                raise ValueError(f"Duplicate attempt {row['tag']} in {run}")
            attempts[attempt] = row
        before = len(tags)
        for scene, attempts in sorted(by_scene.items()):
            if set(attempts) != {"0", "1", "2"}:
                raise ValueError(f"Expected three attempts for {scene} in {split}")
            rows = [attempts[str(i)] for i in range(3)]
            if any(row["timer_exact"] is not True and not row["forced_failure"] for row in rows):
                exclusions.append(scene)
                continue
            scene_inputs = []
            for row in rows:
                if row["forced_failure"]:
                    scene_inputs.append(np.zeros((51, 768), dtype=np.float16))
                    continue
                with np.load(run / "dino" / f"{row['tag']}.npz", allow_pickle=False) as data:
                    index = np.flatnonzero(data["idx"] == row["timer"])
                    if index.size != 1:
                        raise ValueError(f"Missing timer frame for {row['tag']}")
                    scene_inputs.append(data["feat"][index[0]])
            inputs.append(scene_inputs)
            labels.append([row["goal_after_hold"] for row in rows])
            forced.append([row["forced_failure"] for row in rows])
            history.append([row["history"] for row in rows])
            tags.append([row["tag"] for row in rows])
            tasks.append(task_id)
            timers.append(rows[0]["timer"])
        if len(tags) == before:
            raise ValueError(f"No verified {split} scenes for {family}")
    return Evaluation(np.asarray(inputs), np.asarray(labels, dtype=bool), np.asarray(forced, dtype=bool),
                      np.asarray(tasks), np.asarray(timers), np.asarray(history), tags, exclusions)


def retry(accepted, labels):
    allowed = accepted[:, ORDERS]
    positions = np.where(allowed.any(axis=2), allowed.argmax(axis=2), 2)
    chosen = np.take_along_axis(np.broadcast_to(ORDERS, allowed.shape), positions[..., None], axis=2)[..., 0]
    outcomes = np.take_along_axis(labels, chosen, axis=1)
    return outcomes.mean(axis=1), (positions + 1).mean(axis=1)


def task_mean(values, tasks):
    return float(np.mean([np.mean(values[tasks == task]) for task in np.unique(tasks)]))


def accept(scores, forced, threshold):
    return forced.copy() if threshold is None else forced | (scores >= threshold)


def calibration_threshold(scores, data):
    candidates = [None, *np.unique(scores[~data.forced])[::-1].tolist()]

    def key(threshold):
        success, attempts = retry(accept(scores, data.forced, threshold), data.labels)
        return round(task_mean(success, data.tasks), 12), -task_mean(attempts, data.tasks)

    return max(candidates, key=key)


def paired_interval(difference, tasks):
    rng = np.random.default_rng(20261213)
    groups = [difference[tasks == task] for task in np.unique(tasks)]
    boot = []
    for chosen in rng.integers(0, len(groups), size=(5000, len(groups))):
        boot.append(np.mean([rng.choice(groups[i], size=len(groups[i]), replace=True).mean() for i in chosen]))
    return np.quantile(boot, [0.025, 0.975]).tolist()


def fit_predict(train, labels, task_ids, calibration, test, output):
    import torch
    from torch.nn import functional as F

    from verifier_head import Head

    device = torch.device("cuda")
    num_tasks = len(np.unique(test.tasks))
    y = torch.from_numpy(labels).to(device)
    task_ids = torch.from_numpy(task_ids).to(device)
    batch_size, epochs = 256, 30
    predictions = {}
    for name, frames in train.items():
        x = torch.from_numpy(frames).to(device)
        predictions[name] = []
        for seed in FIT_SEEDS:
            torch.manual_seed(seed)
            model = Head(ntask=num_tasks, ntok=51).to(device)
            optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
            updates_per_epoch = (len(y) + batch_size - 1) // batch_size
            decay = torch.optim.lr_scheduler.OneCycleLR(optim, 3e-4, total_steps=epochs * updates_per_epoch)
            for _ in range(epochs):
                for batch in torch.randperm(len(y), device=device).split(batch_size):
                    optim.zero_grad(set_to_none=True)
                    F.binary_cross_entropy_with_logits(model(x[batch], task_ids[batch]), y[batch]).backward()
                    optim.step()
                    decay.step()
            model.eval()
            torch.save(model.state_dict(), output / f"{name}_{seed}.pt")
            estimates = []
            with torch.inference_mode():
                for data in (calibration, test):
                    inputs = torch.from_numpy(data.inputs.reshape(-1, 51, 768)).to(device)
                    tasks = torch.from_numpy(np.repeat(data.tasks, 3)).to(device)
                    scores = torch.cat([model(a, b) for a, b in zip(inputs.split(batch_size), tasks.split(batch_size))])
                    estimates.append(scores.cpu().numpy().reshape(-1, 3))
            predictions[name].append(estimates)
            print(f"Fitted {name} seed {seed}", flush=True)
    return predictions


def compare(predictions, calibration, test, families):
    reports, outcomes = {}, {}
    for arm in ARMS:
        dev_scores = np.mean([pair[0] for pair in predictions[arm]], axis=0)
        scores = np.mean([pair[1] for pair in predictions[arm]], axis=0)
        threshold = calibration_threshold(dev_scores, calibration)
        accepted = accept(scores, test.forced, threshold)
        success, attempts = retry(accepted, test.labels)
        outcomes[arm] = success
        reports[arm] = {
            "threshold": threshold, "mean_hold_success": task_mean(success, test.tasks),
            "mean_attempts": task_mean(attempts, test.tasks),
            "mean_policy_steps": task_mean(attempts * test.timers, test.tasks),
            "task_hold_success": {name: float(success[test.tasks == i].mean()) for i, name in enumerate(families)},
            "keep_rates": {category: {"count": int((test.history == category).sum()),
                                      "keep": float(accepted[test.history == category].mean())}
                           for category in np.unique(test.history)},
            "test_scores": scores.tolist(), "test_accepted": accepted.tolist(),
        }
        reports[arm]["individual_fits"] = []
        for seed, (dev_single, test_single) in zip(FIT_SEEDS, predictions[arm], strict=True):
            single_threshold = calibration_threshold(dev_single, calibration)
            success_single, attempts_single = retry(accept(test_single, test.forced, single_threshold), test.labels)
            reports[arm]["individual_fits"].append({"seed": seed, "threshold": single_threshold,
                                                    "hold_success": task_mean(success_single, test.tasks),
                                                    "mean_attempts": task_mean(attempts_single, test.tasks)})
    delta = outcomes["undo_negatives"] - outcomes["pre_success"]
    retained = ~np.isin(test.tasks, [families.index(f) for f in ("CubeHandover", "StackTwoBlocks")])
    return {
        "test_tags": test.tags, "test_goal_after_hold": test.labels.tolist(),
        "test_history": test.history.tolist(), "test_exact_replay_exclusions": test.exclusions,
        "calibration_exact_replay_exclusions": calibration.exclusions, "methods": reports,
        "timer_without_retries": task_mean(test.labels.mean(axis=1), test.tasks),
        "paired_undo_gain": task_mean(delta, test.tasks),
        "paired_task_and_scene_interval_95": paired_interval(delta, test.tasks),
        "paired_undo_gain_excluding_cube_and_stack": task_mean(delta[retained], test.tasks[retained]),
        "paired_interval_excluding_cube_and_stack": paired_interval(delta[retained], test.tasks[retained]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.manifest.open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    roots = {row["family"]: args.runs / f"roboeval-collection-{row['collector']}" for row in rows}
    if len(roots) != 8:
        raise ValueError("Expected a completed collection for each of the eight RoboEval families")
    inputs, y, tasks, selections = load_training(roots)
    calibration, test = (load_evaluation(roots, split) for split in ("calibration", "test"))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "matched_frames.json").write_text(json.dumps(selections, indent=2) + "\n")
    predictions = fit_predict(inputs, y, tasks, calibration, test, args.output)
    report = compare(predictions, calibration, test, list(roots))
    report.update(fit_seeds=FIT_SEEDS, distinct_training_rollouts=len(selections),
                  train_positive_count=int(y.sum()), train_negative_count=int(len(y) - y.sum()),
                  replaced_negatives=sum(row["replaced_negatives"] for row in selections))
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
