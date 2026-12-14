"""Compare locked reward scores and timers on identical YAM hold labels."""

import argparse
import json
from pathlib import Path

import numpy as np


HEADS = ("libero_continued", "libero_cut", "mixed_continued", "mixed_cut")


def select_stops(scores, threshold):
    deadline = scores.shape[1] - 1
    if threshold is None:
        return np.full(len(scores), deadline)
    fires = scores[:, :deadline] >= threshold
    return np.where(fires.any(axis=1), fires.argmax(axis=1), deadline)


def paired_interval(holds, chosen, rng):
    n = len(chosen)
    weight = np.bincount(chosen, minlength=holds.shape[1]) / n
    model = holds[np.arange(n), chosen]
    selected = rng.integers(0, n, size=(5000, n))
    means = np.empty(len(selected))
    for index, rows in enumerate(selected):
        boot_weight = np.bincount(chosen[rows], minlength=holds.shape[1]) / n
        means[index] = model[rows].mean() - holds[rows].mean(axis=0) @ boot_weight
    return float(holds.mean(axis=0) @ weight), np.percentile(means, [2.5, 97.5]).tolist()


def measure(holds, steps, chosen, rng):
    seed_indices = np.arange(len(holds))
    success = holds[seed_indices, chosen]
    early = steps[chosen] < steps[-1]
    expected, interval = paired_interval(holds, chosen, rng)
    return {
        "holds": int(success.sum()), "trials": len(holds),
        "hold_rate": float(success.mean()), "mean_stop_steps": float(steps[chosen].mean()),
        "early_stops": int(early.sum()), "early_false_stops": int(np.count_nonzero(early & ~success)),
        "matched_time_timer_expected_hold_rate": expected,
        "gain_vs_matched_time_timer": float(success.mean() - expected),
        "paired_seed_interval_95": interval,
    }


def auroc(labels, scores):
    positive = scores[labels]
    negative = scores[~labels]
    if not len(positive) or not len(negative):
        return None
    order = positive[:, None] - negative[None, :]
    return float(np.mean((order > 0) + 0.5 * (order == 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robometer", type=Path, required=True)
    parser.add_argument("--topreward", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.heads, allow_pickle=False) as source:
        weights, locked = source["weights"], source["thresholds"]
    dense = json.loads(args.source_results.read_text())["dense_all"]["primary"]
    thresholds = dict(zip(HEADS, locked.tolist(), strict=True))
    thresholds.update(robometer=dense["robometer"]["threshold"], topreward=dense["topreward_yn"]["threshold"])

    seeds, excluded, holds, current, predictions = [], [], [], [], []
    common_steps = None
    for path in sorted(args.robometer.glob("episode_*.npz")):
        top = json.loads((args.topreward / f"{path.stem}.json").read_text())
        with np.load(path, allow_pickle=False) as data:
            records = json.loads(str(data["records"]))
            x = data["features"]
        seed = records[0]["seed"]
        if any(not row["replay_valid"] for row in records):
            excluded.append(seed)
            continue
        steps = np.array([row["step"] for row in records])
        if common_steps is None:
            common_steps = steps
        np.testing.assert_array_equal(common_steps, steps)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        logits = x @ weights[:, 1:].T + weights[:, 0]
        probability = 1 / (1 + np.exp(-logits))
        scores = dict(zip(HEADS, probability.T.tolist(), strict=True))
        scores["robometer"] = [row["baseline"] for row in records]
        scores["topreward"] = [top[str(step)]["yn"] for step in steps]
        seeds.append(seed)
        holds.append([row["goal_after_hold"] for row in records])
        current.append([row["goal_now"] for row in records])
        predictions.append(scores)
    if not seeds:
        raise RuntimeError("No fully verified YAM episodes")

    hold_array = np.array(holds, dtype=bool)
    now_array = np.array(current, dtype=bool)
    rng = np.random.default_rng(20261210)
    methods = {"deadline": measure(hold_array, common_steps, np.full(len(seeds), len(common_steps) - 1), rng)}
    for name, threshold in thresholds.items():
        scores = np.array([pred[name] for pred in predictions])
        chosen = select_stops(scores, threshold)
        methods[name] = measure(hold_array, common_steps, chosen, rng)
        methods[name]["threshold"] = threshold
        methods[name]["stop_steps"] = common_steps[chosen].tolist()
        methods[name]["goal_now_auroc"] = auroc(now_array, scores)
        methods[name]["goal_after_hold_auroc"] = auroc(hold_array, scores)
    result = {
        "scope": "One matched YAM task. Mixed and LIBERO heads use locked state thresholds; reward judges use prior LIBERO stopping thresholds.",
        "seeds": seeds, "excluded_replay_seeds": excluded, "checkpoints": common_steps.tolist(),
        "methods": methods, "goal_now": current, "goal_after_hold": holds, "scores": predictions,
        "fixed_stop_label_changes": {
            "done_to_failed": int(np.count_nonzero(now_array & ~hold_array)),
            "failed_to_done": int(np.count_nonzero(~now_array & hold_array)),
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {len(seeds)} matched episodes to {args.output}")


if __name__ == "__main__":
    main()
