"""Count useful paired training outcomes. No model fitting or new simulator runs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tarfile
import tempfile

from readout import HERE, read_rows
from override_report import load

DATA = HERE / "results"
LABEL = {(False, True): "continue_only", (True, False): "stop_only",
         (True, True): "both", (False, False): "neither"}


def decisions(row):
    """The original gates and a retrospective fixed grid, all on the same policy trace."""
    a, b = row["pair"]
    yield "release_or_40pct", "event", a, b
    stops = row["holds"]
    rule = row["rules"]
    yield "release_or_120", "event", stops[str(rule["first_guard_or_120"])], stops[str(rule["always_wait"])]
    for t in (40, 80, 120, 160):
        yield "fixed_grid", str(t), stops[str(t)], stops[str(t + 40)]


def count(rows):
    groups = defaultdict(Counter)
    start_ids = defaultdict(set)
    for r in rows:
        for name, when, a, b in decisions(r):
            cell = (name, r["task"], when)
            if a["forced_failure"]:
                groups[cell]["already_terminated"] += 1
                continue
            if a["steps"] > b["steps"] or not a["prefix_exact"] or not b["prefix_exact"]:
                raise ValueError(r["tag"])
            # Forced termination during continuation counts as failure. No new
            # decision is available once termination has already happened.
            label = LABEL[a["end"], b["end"]]
            groups[cell][label] += 1
            start_ids[name, label].add(r["tag"])
    hist = {}
    for name in sorted(set(k[0] for k in groups)):
        cells = {task + "/" + t: c for (key, task, t), c in groups.items() if key == name}
        total = sum(cells.values(), Counter())
        stats = {k: total[k] for k in LABEL.values()}
        hist[name] = dict(counts=stats, eligible=sum(stats.values()),
                          excluded_after_termination=total["already_terminated"],
                          different_starts={k: len(start_ids[name, k]) for k in LABEL.values()},
                          cells_with_both_preferences=[k for k, c in cells.items()
                                                      if c["continue_only"] and c["stop_only"]],
                          by_task_and_time=cells)
    return hist


def audit():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with tarfile.open(DATA / "inputs.tar.gz") as tar:
            tar.extractall(root, filter="data")
        rows = read_rows(root)
        load(rows, root, DATA / "override_kernel.npz")
        if len(rows) != 240 or len({r["tag"] for r in rows}) != len(rows):
            raise ValueError("Archived episodes are missing or duplicated")
        result = {}
        for split, size in (("train", 128), ("calibration", 48), ("fresh", 64)):
            part = [r for r in rows if r["split"] == split]
            if len(part) != size:
                raise ValueError(split)
            result[split] = count(part)
            for name, summary in result[split].items():
                expected = size * (4 if name == "fixed_grid" else 1)
                if summary["eligible"] + summary["excluded_after_termination"] != expected:
                    raise ValueError((split, name))
    old = json.loads((HERE / "evidence/intervention.json").read_text())["all_trials"]["outcomes"]
    if result["fresh"]["release_or_40pct"]["counts"] != dict(
            continue_only=old["helped"], stop_only=old["harmed"],
            both=old["both_good"], neither=old["both_bad"]):
        raise ValueError("Development pairs disagree with the intervention audit")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "evidence/decision_coverage.json")
    args = parser.parse_args()
    report = audit()
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    for k, s in report["train"].items():
        print(k, s["eligible"], s["counts"], s["different_starts"], s["cells_with_both_preferences"])
