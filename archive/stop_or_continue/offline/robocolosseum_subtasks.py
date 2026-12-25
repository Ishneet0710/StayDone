"""Summarize six development groups from pinned YAM logs without reading any videos."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from audit_robocolosseum import DATASET, REVISION, fetch, inventory, single_path

# These IDs refer to the published annotation definitions. The groups are an explicit
# allowlist. Additional policy families and tasks are reserved for later evaluation.
TASKS = {
    "cups": (["Left_pickup", "Right_pickup", "Left_drop", "Right_drop"], [3, 4]),
    "drawer": (["Left_pickup", "Right_pickup", "Right_drop", "Close_drawer"], [3]),
    "microwave": (["Left_open", "Right_pickup", "Left_close"], [2]),
}
ROOT = Path(__file__).resolve().parents[1] / "results/release_history_2026-12-14"


def summarize(task, episodes):
    names, milestones = TASKS[task]
    ids = [str(i+1) for i in range(len(names))]
    if not episodes or len({r["episode"] for r in episodes}) != len(episodes):
        raise ValueError("Missing logs or duplicate episode IDs")
    patterns, outcomes = Counter(), Counter()
    reached, incomplete = 0, 0
    for row in episodes:
        if row["annotated"] is False:
            continue  # Unannotated logs can have a default 'failure' label.
        scores = row["subtask_scores"]
        if (row["annotated"] is not True or scores.keys() != set(ids)
                or any(x not in (0, 1) for x in scores.values())):
            raise ValueError("Unexpected task annotations")
        expected = "success" if all(scores.values()) else "partial" if any(scores.values()) else "failure"
        if row["outcome"] != expected:
            raise ValueError("Inconsistent full-task label")
        outcomes[expected] += 1
        patterns["".join(str(int(scores[k])) for k in ids)] += 1
        if any(scores[str(i)] for i in milestones):
            reached += 1
            incomplete += expected != "success"
    return dict(logs=len(episodes), annotated=sum(outcomes.values()),
                excluded=len(episodes)-sum(outcomes.values()), patterns=dict(sorted(patterns.items())),
                **{k: outcomes[k] for k in ("success", "partial", "failure")},
                milestone=reached, milestone_without_full_success=incomplete)


def run(cache, output, offline):
    groups = {}
    for task, (names, indices) in TASKS.items():
        for policy in ("pi05", "gr00t"):
            group = f"{task}-{policy}"
            entries = None if offline else inventory(group, REVISION)
            files = {}
            for name in ("episode_logs.json", f"annotation_{task}.yaml"):
                dest = cache / f"{group}-{name}"
                if entries is not None:
                    path = single_path(entries, name)
                    fetch(path, entries[path], dest, REVISION)
                files[name] = sha256(dest.read_bytes()).hexdigest()
            schema = (cache / f"{group}-annotation_{task}.yaml").read_text()
            specs = re.findall(r"^  - id: (\d+)\n    name: (\w+)", schema, re.M)
            if specs != [(str(i), v) for i, v in enumerate(names, 1)]:
                raise ValueError(f"Changed subtask definitions for {group}")
            log = json.loads((cache / f"{group}-episode_logs.json").read_text())
            if (log["task_spec"] != f"../annotation_{task}.yaml"
                    or not log["run"].endswith("_" + {"gr00t": "GROOT", "pi05": "PI05"}[policy])):
                raise ValueError(f"Wrong task or policy in {group}")
            counts = summarize(task, log["episodes"])
            groups[group] = dict(run=log["run"], sha256=files, ordered_names=names,
                                 milestone_any=[names[i-1] for i in indices], **counts)
            print(group, counts)
    result = dict(dataset=DATASET, revision=REVISION, groups=groups)
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "robocolosseum.json")
    args = parser.parse_args()
    run(args.cache, args.output, args.offline)
