"""Apply the original LIBERO-trained heads and thresholds to RoboEval clips."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from analyze_transfer import NAMES, ROOT, original, paired_interval


def load_target(path):
    records, features, probe, probe_features = [], [], [], []
    early, early_features = [], []
    for item in sorted(path.glob("*.npz")):
        with np.load(item, allow_pickle=False) as data:
            rows = json.loads(str(data["records"]))
            if "intervention" in rows[0]:
                count, target_rows, target_features = 1, probe, probe_features
            elif rows[0].get("fixed_early_time"):
                count, target_rows, target_features = 2, early, early_features
            else:
                count, target_rows, target_features = 3, records, features
            if len(rows) != count or len(data["features"]) != count:
                raise ValueError(f"Expected {count} paired checkpoints in {item}")
            target_rows.extend(rows)
            target_features.append(data["features"])

    def normalize(stacks):
        if not stacks:
            return None
        x = np.concatenate(stacks)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    return (records, normalize(features)), (probe, normalize(probe_features)), (early, normalize(early_features))


def load_locked_heads(saved):
    models = []

    def make_model(**args):
        model = LogisticRegression(**args)
        models.append(model)
        return model

    with patch.object(original, "LogisticRegression", make_model):
        reconstructed = original.evaluate(*original.load_features(ROOT / "features"))
    expected = saved["paired_test_predictions"]
    observed = reconstructed["paired_test_predictions"]
    assert len(expected) == len(observed) == 600
    assert all((a["task_id"], a["attempt"], a["step"]) == (b["task_id"], b["attempt"], b["step"])
               for a, b in zip(expected, observed))
    for name in NAMES:
        np.testing.assert_allclose([r["scores"][name] for r in expected],
                                   [r["scores"][name] for r in observed], atol=1e-3)
    return dict(zip(("narrow_continued", "broad_continued", "broad_cut"), models))


def state_results(rows, scores, names, thresholds):
    assert len(rows) > 0
    y = np.array([row["goal_holds"] for row in rows], dtype=bool)
    undone = ~y & np.array([row["previously_reached"] for row in rows], dtype=bool)
    tasks = np.array([row["task"] for row in rows])
    report = {}
    for name in names:
        ps = scores[name]
        result = original.metrics(ps, thresholds[name], y, undone)
        result["within_task_aurocs"] = {}
        for task in np.unique(tasks):
            mask = tasks == task
            result["within_task_aurocs"][task] = (
                float(roc_auc_score(y[mask], ps[mask])) if np.unique(y[mask]).size == 2 else None
            )
        report[name] = result
    compared = {}
    for name in names:
        if name == "broad_continued":
            continue
        ref = scores[name] >= thresholds[name]
        broad = scores["broad_continued"] >= thresholds["broad_continued"]
        accuracy = paired_interval((broad == y).astype(float) - (ref == y), tasks)
        auc_pairs = {task: v - report[name]["within_task_aurocs"][task]
                     for task, v in report["broad_continued"]["within_task_aurocs"].items()
                     if v is not None}
        auc = None
        if len(auc_pairs) >= 2:
            auc = paired_interval(np.array(list(auc_pairs.values())), np.array(list(auc_pairs)))
        elif auc_pairs:
            auc = {"mean": next(iter(auc_pairs.values())), "interval_95": None}
        compared[name] = {"accuracy_delta": accuracy, "within_task_auroc_delta": auc,
                          "number_of_tasks_in_auroc_interval": len(auc_pairs)}
    return {"models": report, "paired_broad_continued_minus_reference": compared}


def stopping(rows, scores, deadlines, thresholds):
    holds = np.array([row["after_100_step_hold"] for row in rows], dtype=bool)
    steps = np.array([row["step"] for row in rows])
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row["task"], row["seed"]].append(i)
    groups = sorted(grouped)
    tasks = np.array([group[0] for group in groups])
    indices = np.array([sorted(grouped[key], key=lambda i: steps[i]) for key in groups])
    assert indices.shape == (len(groups), 3) and np.all(steps[indices[:, -1]] == deadlines[indices[:, -1]])
    chosen = {"timer": indices[:, -1]}
    slots = {}
    for name, ps in scores.items():
        accepted = ps[indices] >= thresholds[name]
        stops = np.where(accepted.any(axis=1), accepted.argmax(axis=1), 2)
        chosen[name] = indices[np.arange(len(indices)), stops]
        slots[name] = stops
    broad = chosen["broad_continued"]
    matched_timer = np.empty(len(indices), dtype=float)
    for task in np.unique(tasks):
        these = tasks == task
        rates = np.bincount(slots["broad_continued"][these], minlength=3) / these.sum()
        matched_timer[these] = holds[indices[these]] @ rates
    return {
        "models": {
            name: {"hold_success": holds[idx].mean(), "mean_stop_steps": steps[idx].mean(),
                   "mean_fraction_of_deadline": np.mean(steps[idx] / deadlines[idx]),
                   "n": len(idx)} for name, idx in chosen.items()
        },
        "paired_broad_continued_minus_reference": {
            name: {"hold_success_delta": paired_interval(holds[broad].astype(float) - holds[idx], tasks),
                   "hold_success_disagreements": int(np.count_nonzero(holds[broad] != holds[idx])),
                   "mean_stop_steps_delta": paired_interval(steps[broad] - steps[idx], tasks)}
            for name, idx in chosen.items() if name != "broad_continued"
        },
        "score_free_timer_matched_to_broad_stop_counts": {
            "scope": "Expected hold success if the broad model's three stop counts on each task are assigned uniformly to that task's episodes. The stop-time distribution is exactly matched. This comparison is an offline timing control.",
            "hold_success": float(matched_timer.mean()),
            "broad_continued_minus_timer": paired_interval(holds[broad].astype(float) - matched_timer, tasks),
        },
    }


def undo_probe(rows, x, heads, thresholds):
    pairs = defaultdict(dict)
    for i, row in enumerate(rows):
        pairs[row["seed"]][row["intervention"]] = i
    complete = [p for p in pairs.values() if set(p) == {"stay", "release"}]
    valid = [p for p in complete if rows[p["stay"]]["goal_holds"] and not rows[p["release"]]["goal_holds"]]
    predictions = {name: head.predict_proba(x)[:, 1] for name, head in heads.items()}
    predictions["robometer"] = np.array([row["baseline"] for row in rows])
    report = {}
    if valid:
        keep = np.array([p["stay"] for p in valid])
        undo = np.array([p["release"] for p in valid])
        for name, ps in predictions.items():
            margins = ps[keep] - ps[undo]
            report[name] = {
                "paired_correct_order_count": int((margins > 0).sum()),
                "paired_tie_count": int((margins == 0).sum()),
                "paired_mean_margin": float(margins.mean()),
                "false_accepts_on_release": int((ps[undo] >= thresholds[name]).sum()),
                "false_rejects_on_stay": int((ps[keep] < thresholds[name]).sum()),
            }
    return {
        "scope": "Supplemental controlled LiftPot undo probe. Both branches share an ACT policy prefix through the midpoint, where the simulator predicate must be true. The stay branch keeps the last actuator commands and the release branch opens the grippers. Comparisons include seed pairs where the simulator confirms that staying succeeds and release undoes completion. This probe has one task.",
        "number_of_complete_pairs": len(complete),
        "number_of_state_validated_pairs": len(valid),
        "models": report,
        "predictions": [dict(row, scores={name: float(ps[i]) for name, ps in predictions.items()})
                        for i, row in enumerate(rows)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("libero_reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    saved = json.loads(args.libero_reference.read_text())
    heads = load_locked_heads(saved)
    (rows, x), (probe, probe_x), (early, early_x) = load_target(args.features)
    assert all(np.isfinite(x.ravel()))
    ps = {name: head.predict_proba(x)[:, 1] for name, head in heads.items()}
    ps["robometer"] = np.array([row["baseline"] for row in rows])
    yth = {name: saved["models"][name]["threshold"] for name in NAMES}
    hth = {name: saved["hold_evaluation"]["fixed_stop"][name]["threshold"] for name in NAMES}
    nsteps = np.array([row["step"] for row in rows])
    deadline = np.array([row["deadline"] for row in rows])
    at_deadline = nsteps == deadline
    report = {
        "scope": "Exploratory zero-target-label transfer of three LIBERO-trained linear heads on frozen Robometer-4B features and frozen Robometer itself. LIBERO thresholds are fixed. Candidate checkpoints are 50, 75 and 100 percent of each task's RoboEval challenge deadline. The official LocalModels policies are run through the full time budget, and the simulator is replayed with no new actions for 100 steps from each checkpoint.",
        "n_rollouts": int(at_deadline.sum()),
        "n_paired_predictions": len(rows),
        "target_policies": {
            "LiftPot": "LocalModels ACT with GRPO",
            "PackBox": "LocalModels RGB-D controller",
            "RotateValve": "LocalModels RGB-D controller",
            "StackTwoBlocks": "LocalModels RGB-D controller",
        },
        "state_thresholds_from_libero": yth,
        "stopping_thresholds_from_libero": hth,
        "unhealthy_by_deadline": sum(r["unhealthy_by_checkpoint"] for i, r in enumerate(rows) if at_deadline[i]),
        "at_challenge_deadline": state_results(
            [r for i, r in enumerate(rows) if at_deadline[i]], {m: ps[m][at_deadline] for m in NAMES},
            NAMES, yth,
        ),
        "by_checkpoint_fraction": {},
        "after_100_step_hold": stopping(rows, ps, deadline, hth),
        "predictions": [dict(row, scores={name: float(ps[name][i]) for name in NAMES})
                        for i, row in enumerate(rows)],
    }
    for p in (0.5, 0.75):
        idx = nsteps == (p * deadline).astype(int)
        report["by_checkpoint_fraction"][str(p)] = state_results(
            [r for i, r in enumerate(rows) if idx[i]], {m: ps[m][idx] for m in NAMES}, NAMES, yth,
        )
    if probe:
        report["controlled_liftpot_release"] = undo_probe(probe, probe_x, heads, yth)
    if early:
        early_ps = {name: head.predict_proba(early_x)[:, 1] for name, head in heads.items()}
        early_ps["robometer"] = np.array([row["baseline"] for row in early])
        report["fixed_early_checkpoints"] = {}
        for step in (40, 80):
            idx = np.array([row["step"] == step for row in early])
            report["fixed_early_checkpoints"][str(step)] = state_results(
                [row for row, include in zip(early, idx) if include],
                {m: early_ps[m][idx] for m in NAMES}, NAMES, yth,
            )
        report["fixed_early_checkpoint_predictions"] = [
            dict(row, scores={name: float(early_ps[name][i]) for name in NAMES})
            for i, row in enumerate(early)
        ]
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
