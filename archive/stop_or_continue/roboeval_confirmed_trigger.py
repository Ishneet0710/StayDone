"""Confirm two consecutive Robometer readings after 40% of the normal action deadline."""

import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np

from roboeval_timing import INTERVAL_STEPS, Start, read_jsonl, read_scores, write_json


FIRST_ALLOWED_FRACTION = 0.40


def confirm_scores(steps, scores, seconds, deadline):
    if len(steps) != len(scores) or len(steps) != len(seconds) or np.any(np.diff(steps) != INTERVAL_STEPS):
        raise ValueError("The sensitivity check needs consecutive recorded score steps")
    eligible = np.flatnonzero(steps[1:] >= FIRST_ALLOWED_FRACTION * deadline) + 1
    cost = seconds[eligible].copy()
    if len(eligible):
        cost[0] += seconds[eligible[0] - 1]
    return steps[eligible], np.minimum(scores[eligible - 1], scores[eligible]), cost


def prepare(source, output):
    (output / "scores").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "split_ids.jsonl", output / "split_ids.jsonl")
    for row in read_jsonl(output / "split_ids.jsonl"):
        start = Start(**row)
        steps, scores, seconds = confirm_scores(*read_scores(source, start), start.deadline)
        target = output / "scores" / f"{start.tag}.npz"
        temp = target.with_suffix(".npz.part")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, steps=steps, scores=scores, seconds=seconds)
        temp.replace(target)
    write_json(output / "confirmation_rule.json", {
        "rule": "Two consecutive Robometer readings reach the same frozen threshold",
        "first_allowed_deadline_fraction": FIRST_ALLOWED_FRACTION,
        "source_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
        "split": "development sensitivity on the existing readout; calibration uses only source calibration starts",
        "wall_clock": "scoring begins one interval before the first eligible boundary",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
