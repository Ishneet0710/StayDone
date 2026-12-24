"""Prepare LIBERO training pairs for the first fixed-time stopping comparison.

Input is collect.py or replay_stops.py output. Only the training suites are read.
The optional clip files work with scripts/score_robometer_clips.py. Keep simulator
labels outside those files, keyed by the common reset and the decision time.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

STOPS = (260, 390, 520)
SUITES = ("libero_object", "libero_spatial")
TRAINING_TASKS = {(suite, task) for suite in SUITES for task in range(10)}
RESETS_PER_TASK = 40


def frame_indices(steps, stop):
    """Use the collector's regular timestamps even if extra event frames exist."""
    regular = np.r_[1, np.arange(10, stop + 1, 10)]
    times = regular[np.rint(np.linspace(0, len(regular) - 1, 8)).astype(int)]
    ids = np.searchsorted(steps, times)
    if (times[-1] != stop or np.any(ids >= len(steps))
            or not np.array_equal(steps[ids], times)):
        raise ValueError(f"Missing scheduled frames at or before step {stop}")
    return ids


def camera_clips(data):
    import cv2

    steps, offsets, jpeg = data["frame_steps"], data["jpeg_offsets"], data["jpeg"]
    if (steps.ndim != 1 or not np.issubdtype(steps.dtype, np.integer)
            or np.any(steps[1:] <= steps[:-1]) or offsets.shape != (len(steps) + 1,)
            or offsets[0] != 0 or offsets[-1] != len(jpeg)
            or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("Invalid camera timestamps or JPEG offsets")
    clips = []
    for stop in STOPS[:-1]:
        images = []
        for i in frame_indices(steps, stop):
            image = cv2.imdecode(jpeg[offsets[i]:offsets[i + 1]], cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable camera frame at {steps[i]}")
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        clips.append(np.stack(images))
    return np.stack(clips)


def labels(data, meta):
    steps, holds, trace = data["hold_steps"], data["hold_traces"], data["trace"]
    if (steps.ndim != 1 or not np.issubdtype(steps.dtype, np.integer)
            or np.any(steps[1:] <= steps[:-1]) or holds.shape != (len(steps), 100)
            or trace.shape != (STOPS[-1],) or not np.isin(holds, [0, 1]).all()
            or not np.isin(trace, [0, 1]).all()):
        raise ValueError("Invalid hold or rollout trace")
    outcomes = {}
    for stop in STOPS:
        idx = np.flatnonzero(steps == stop)
        expected = meta["hold_success"].get(str(stop))
        if (len(idx) != 1 or type(expected) is not bool
                or bool(holds[idx[0], -1]) != expected):
            raise ValueError(f"Missing or inconsistent hold at {stop}")
        outcomes[stop] = expected
    return [dict(step=a, later_step=b, current=bool(trace[a - 1]),
                 stop=outcomes[a], defer=outcomes[b])
            for a, b in zip(STOPS, STOPS[1:])]


def coverage(pairs):
    counts = Counter((p["stop"], p["defer"]) for p in pairs)
    early, late, both = counts[True, False], counts[False, True], counts[True, True]
    return dict(n=len(pairs), stop_only=early, defer_only=late, both=both,
                neither=counts[False, False], stop_success=both + early,
                defer_success=both + late, hindsight_success=both + early + late,
                extra_over_best_fixed=min(early, late))


def prepare(roots, output, export_clips=False):
    if output.exists():
        raise FileExistsError(f"Use a new directory for the comparison: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    by_cell = defaultdict(list)
    resets = {}
    paths = sorted(p for root in roots for suite in SUITES
                   for p in root.glob(f"{suite}_*.npz"))
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "paired"
        stage.mkdir()
        if export_clips:
            (stage / "clips").mkdir()
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["metadata"]))
                suite, task, attempt = meta["suite"], meta["task_id"], meta["attempt"]
                key = f"{suite}_{task:02d}_{attempt:03d}"
                if (meta["split"] != "train" or (suite, task) not in TRAINING_TASKS
                        or key != path.stem or key in resets):
                    raise ValueError(f"Unexpected or duplicate training reset: {path}")
                pairs = labels(data, meta)
                clips = camera_clips(data)
                resets[key] = pairs
                for pair, clip in zip(pairs, clips):
                    digest = hashlib.sha256(meta["instruction"].encode())
                    digest.update(clip)
                    pair["clip_id"] = digest.hexdigest()
                    by_cell[suite, task, pair["step"]].append(pair)
                if export_clips:
                    records = [dict(instruction=meta["instruction"], step=p["step"],
                                    clip_id=p["clip_id"], split="train") for p in pairs]
                    np.savez_compressed(stage / "clips" / path.name,
                                        records=json.dumps(records), clips=clips)
        cells = {}
        for suite, task in sorted(TRAINING_TASKS):
            for t in STOPS[:-1]:
                cell = by_cell[suite, task, t]
                if len(cell) != RESETS_PER_TASK:
                    raise ValueError(f"Expected {RESETS_PER_TASK} training resets "
                                     f"for {suite}/{task}, got {len(cell)}")
                cells[f"{suite}/{task:02d}/{t}"] = coverage(cell)
        report = dict(resets=len(resets), pairs=sum(c["n"] for c in cells.values()),
                      cells_with_both_directions=sum(c["extra_over_best_fixed"] > 0
                                                     for c in cells.values()),
                      extra_over_task_and_time=sum(c["extra_over_best_fixed"]
                                                   for c in cells.values()), cells=cells)
        (stage / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
        (stage / "labels.json").write_text(json.dumps(resets, indent=2) + "\n")
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--export-clips", action="store_true")
    args = parser.parse_args()
    summary = prepare(args.input, args.output, args.export_clips)
    print(json.dumps({k: v for k, v in summary.items() if k != "cells"}))
