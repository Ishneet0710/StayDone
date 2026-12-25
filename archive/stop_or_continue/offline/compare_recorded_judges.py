"""Compare frozen judge scores against recorded RoboColosseum outcomes and visible intervals."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def score_trial(trial, preview, robometer, topreward, thresholds):
    with np.load(robometer / f"{trial['id']}.npz", allow_pickle=False) as data:
        records = json.loads(str(data["records"]))
    top_scores = json.loads((topreward / f"{trial['id']}.json").read_text())
    expected = [int(row["step"]) for row in records]
    if not expected or expected != sorted(set(expected)) or set(top_scores) != {str(step) for step in expected}:
        raise ValueError(f"Checkpoint mismatch for {trial['id']}")
    if expected[-1] != trial["frames"] - 1 or not records[-1]["complete_capture"]:
        raise ValueError(f"No terminal score for {trial['id']}")
    methods = {}
    for method, scores in (
        ("robometer", [float(row["baseline"]) for row in records]),
        ("topreward", [float(top_scores[str(step)]["yn"]) for step in expected]),
    ):
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite {method} scores for {trial['id']}")
        chosen = next((row for row, score in zip(records, scores, strict=True) if score >= thresholds[method]), None)
        when = None if chosen is None else chosen["video_time_s"]
        if when is None:
            status = "no_trigger"
        elif preview and when <= float(preview["clear_incomplete_through_s"]):
            status = "visible_incomplete"
        elif preview and preview["first_clear_completion_s"] and when >= float(preview["first_clear_completion_s"]):
            status = "at_or_after_clear_completion"
        else:
            status = "unverified"
        methods[method] = {"terminal_score": scores[-1], "first_trigger_video_s": when, "trigger_status": status,
                           "first_trigger_at_terminal": bool(chosen and chosen["complete_capture"])}
    prefixes = [
        {"trial": trial["id"], "group": trial["group"], "frame": step, "video_time_s": row["video_time_s"],
         "terminal": row["complete_capture"], "human_outcome": trial["human_outcome"], "robometer": row["baseline"],
         "topreward_yn": top_scores[str(step)]["yn"], "topreward_true_false": top_scores[str(step)]["margin"]}
        for row, step in zip(records, expected, strict=True)
    ]
    if not np.isfinite([row["topreward_true_false"] for row in prefixes]).all():
        raise ValueError(f"Nonfinite TOPReward true-false scores for {trial['id']}")
    return {"id": trial["id"], "group": trial["group"], "human_success": trial["human_outcome"] == "success",
            "manual_preview": preview is not None, "methods": methods}, prefixes


def auroc(positive, negative):
    positive, negative = np.asarray(positive), np.asarray(negative)
    difference = positive[:, None] - negative[None, :]
    return float(np.mean((difference > 0) + 0.5 * (difference == 0))) if difference.size else None


def summarize(rows, method):
    positive = [row["methods"][method]["terminal_score"] for row in rows if row["human_success"]]
    negative = [row["methods"][method]["terminal_score"] for row in rows if not row["human_success"]]
    results = [row["methods"][method] for row in rows]
    return {"trials": len(rows), "successes": len(positive), "failures_or_partial": len(negative),
            "terminal_auroc": auroc(positive, negative),
            "preterminal_triggers": sum(result["first_trigger_video_s"] is not None
                                        and not result["first_trigger_at_terminal"] for result in results),
            "trigger_counts": dict(Counter(result["trigger_status"] for result in results)),
            "preview_trigger_counts": dict(Counter(row["methods"][method]["trigger_status"]
                                                   for row in rows if row["manual_preview"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--visual-preview", type=Path, required=True)
    parser.add_argument("--robometer", type=Path, required=True)
    parser.add_argument("--topreward", type=Path, required=True)
    parser.add_argument("--source-stopping-results", type=Path, required=True)
    parser.add_argument("--prefix-scores", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    trials = [json.loads(line) for line in args.trials.read_text().splitlines()]
    if not trials or any(row["split"] != "development" or not row["human_annotated"] for row in trials):
        raise ValueError("This audit requires human-annotated development recordings")
    if len({row["id"] for row in trials}) != len(trials):
        raise ValueError("Duplicate development trial identifiers")
    with args.visual_preview.open() as file:
        preview = {row["trial"]: row for row in csv.DictReader(file)}
    locked = json.loads(args.source_stopping_results.read_text())["methods"]
    thresholds = {name: float(locked[name]["threshold"]) for name in ("robometer", "topreward")}
    scored = [score_trial(row, preview.get(row["id"]), args.robometer, args.topreward, thresholds) for row in trials]
    rows = [row for row, _ in scored]
    prefixes = [prefix for _, trial_prefixes in scored for prefix in trial_prefixes]
    summary = {"thresholds": thresholds,
               "scope": "Recorded visual outcomes on development trials. Unexecuted stop outcomes are unavailable.",
               "scored_prefixes": len(prefixes), "trials": rows, "groups": {}}
    for group in sorted({row["group"] for row in rows}):
        selected = [row for row in rows if row["group"] == group]
        summary["groups"][group] = {method: summarize(selected, method) for method in thresholds}
        terminal = [row for row in prefixes if row["group"] == group and row["terminal"]]
        summary["groups"][group]["topreward"]["terminal_true_false_auroc"] = auroc(
            [row["topreward_true_false"] for row in terminal if row["human_outcome"] == "success"],
            [row["topreward_true_false"] for row in terminal if row["human_outcome"] != "success"],
        )
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if args.prefix_scores:
        with args.prefix_scores.open("w", newline="") as file:
            output = csv.DictWriter(file, fieldnames=tuple(prefixes[0]), lineterminator="\n")
            output.writeheader()
            output.writerows(prefixes)


if __name__ == "__main__":
    main()
