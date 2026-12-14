"""Summarize reach, loss, and replay-verified hold outcomes in MolmoSpaces."""

import argparse
import json
from pathlib import Path


def reached_then_lost(trace):
    return True in trace and False in trace[trace.index(True) + 1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--array-id", required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text())
    houses = {record["staydone_episode_id"]: record["house_index"] for record in benchmark}
    prefix = f"molmo-hold-{args.array_id}["
    rows = []
    for run in sorted(args.runs.iterdir()):
        if not run.name.startswith(prefix):
            continue
        for path in sorted(run.glob("fork_*.json")):
            row = json.loads(path.read_text())
            row["house"] = houses[row["seed"]]
            rows.append(row)
    ids = [row["seed"] for row in rows]
    if len(ids) != len(houses) or set(ids) != set(houses):
        raise RuntimeError(f"Expected each benchmark rollout once, found IDs {ids}")

    pairs = [row for row in rows if row.get("replay_valid") and row.get("selected_stable_success")]
    report = {
        "scope": "Randomly selected development houses, one released placement task per house.",
        "rollouts": len(rows),
        "reached_goal": sum(row["ever_succeeded"] for row in rows),
        "reached_then_lost_goal": sum(reached_then_lost(row["success_trace"]) for row in rows),
        "goal_at_deadline": sum(row["success_at_end"] for row in rows),
        "replay_verified": sum(bool(row.get("replay_valid")) for row in rows),
        "verified_forks_at_stable_success": len(pairs),
        "hold_end_success": sum(row["hold_trace"][-1] for row in pairs),
        "continue_end_success": sum(row["continue_trace"][-1] for row in pairs),
        "hold_only_success": sum(row["hold_trace"][-1] and not row["continue_trace"][-1] for row in pairs),
        "continue_only_success": sum(row["continue_trace"][-1] and not row["hold_trace"][-1] for row in pairs),
        "episodes": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "episodes"}))


if __name__ == "__main__":
    main()
