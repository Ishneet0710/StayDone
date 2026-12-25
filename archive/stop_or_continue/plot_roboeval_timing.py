"""Plot observed success and executed policy time for the two RoboEval timing pilots."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


def load_pairs(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {row["tag"]: row for row in rows if not row["excluded"]}


def measure(rows, branch):
    outcomes = [row[branch] for row in rows.values()]
    if not outcomes or any(not run["prefix_exact"] or run["end"] is None for run in outcomes):
        raise ValueError(f"Cannot compare an unverified {branch} replay")
    return mean(run["steps"] for run in outcomes) / 20, 100 * mean(run["end"] for run in outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    primary = load_pairs(args.report_dir / "pairs.jsonl")
    later = load_pairs(args.report_dir / "confirmed-trigger" / "pairs.jsonl")
    if primary.keys() != later.keys():
        raise ValueError("Both trigger protocols must use the same development starts")
    deadline = measure(primary, "deadline_outcome")
    if deadline != measure(later, "deadline_outcome"):
        raise ValueError("The two protocols disagree on their shared deadline control")

    figure, axis = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    for rows, label, color in (
        (primary, "First crossing", "#245b90"),
        (later, "Later confirmed crossing", "#a24b18"),
    ):
        now, wait = (measure(rows, branch) for branch in ("now", "wait"))
        axis.plot(*zip(now, wait), color=color, linewidth=1, alpha=0.55)
        axis.scatter(*now, color=color, marker="o", s=50)
        axis.scatter(*wait, color=color, marker="s", s=48)
        axis.plot([], [], color=color, linewidth=2, label=label)
    axis.scatter(*deadline, color="#525252", marker="D", s=45, label="Deadline")
    axis.scatter([], [], color="#525252", marker="o", s=32, label="Stop now")
    axis.scatter([], [], color="#525252", marker="s", s=32, label="Wait 10 steps")
    axis.set_xlabel("Mean executed policy time (simulated seconds)")
    axis.set_ylabel("Success after hold (%)")
    axis.set_ylim(35, 75)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#d9d9d9", linewidth=0.75)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, ncol=2, loc="lower right")
    figure.savefig(args.output, dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
