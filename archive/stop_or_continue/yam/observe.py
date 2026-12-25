"""Read recorded YAM episodes, comparing sent commands with measured gripper openings.

Accepts one JSON object per line or a LeRobot data parquet. No device or network IO.
The printed cues are descriptive events only. They do not indicate task success.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys


class GripperCues:
    """Two-arm release, then a new right close streak and right opening."""

    def __init__(self):
        self.run = [0, 0]
        self.armed = [False, False]
        self.first = None
        self.second = None

    def update(self, frame, time, pair):
        if self.second is not None:
            return
        for i, value in enumerate(pair):
            self.run[i] = self.run[i] + 1 if value <= .2 else 0
            self.armed[i] |= self.run[i] >= 3
        if self.first is None:
            if all(self.armed) and min(pair) >= .8:
                self.first = (frame, time)
                self.run[1] = 0
                self.armed[1] = False
        elif self.armed[1] and pair[1] >= .8:
            self.second = (frame, time)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def grippers(vector):
    if len(vector) != 14 or not all(number(x) for x in vector):
        raise ValueError("Expected 14 finite joint and gripper positions")
    pair = vector[6], vector[13]
    # Slight overshoot occurs in the recorded policy outputs. Never clip values.
    if min(pair) < -.05 or max(pair) > 1.05:
        raise ValueError("Check gripper units and field order")
    return pair


class Episode:
    def __init__(self, episode_index):
        self.index = episode_index
        self.action = GripperCues()
        self.state = GripperCues()
        self.frames = 0
        self.last = None
        self.intervals = []

    def add(self, frame, time, action, state):
        if type(frame) is not int or frame != self.frames:
            raise ValueError(f"Episode {self.index} expected frame {self.frames}, got {frame}")
        if not number(time) or time < 0 or (self.last is not None and time <= self.last):
            raise ValueError("Timestamps must increase within each episode")
        sent, measured = grippers(action), grippers(state)
        self.action.update(frame, time, sent)
        self.state.update(frame, time, measured)
        if self.last is not None:
            self.intervals.append(time - self.last)
        self.last = time
        self.frames += 1

    def result(self, task):
        if not self.intervals:
            raise ValueError("Need at least two frames per episode")
        row = dict(task=task, episode_index=self.index, frames=self.frames,
                   mean_hz=round(len(self.intervals) / sum(self.intervals), 2),
                   max_interval_ms=round(max(self.intervals) * 1000, 2))
        for key in ("first", "second"):
            a, s = getattr(self.action, key), getattr(self.state, key)
            row[key + "_command_frame"] = a[0] if a else None
            row[key + "_state_frame"] = s[0] if s else None
            row[key + "_gap_ms"] = round((s[1] - a[1]) * 1000, 2) if a and s else None
        return row


def rows(path):
    if path.suffix == ".parquet":
        import duckdb
        # A single data shard in acquisition order, restricted to the selected file.
        data = duckdb.read_parquet(str(path)).order('"index"')
        yield from data.project('episode_index, frame_index, timestamp, action, "observation.state"').fetchall()
    else:
        with path.open() as stream:
            for line in stream:
                x = json.loads(line)
                yield x["episode_index"], x["frame_index"], x["timestamp"], x["action"], x["observation.state"]


def summarize(task, items):
    seen = set()
    current = None
    for index, frame, time, action, state in items:
        if type(index) is not int or index < 0:
            raise ValueError("Invalid episode index")
        if current is None or index != current.index:
            if index in seen:
                raise ValueError("Episode split across disjoint blocks")
            if current is not None:
                yield current.result(task)
            current = Episode(index)
            seen.add(index)
        current.add(frame, time, action, state)
    if current is None:
        raise ValueError("Empty episode file")
    yield current.result(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("cups", "drawer"), required=True)
    parser.add_argument("recording", type=Path, help="One JSONL or LeRobot data parquet file")
    args = parser.parse_args()
    results = list(summarize(args.task, rows(args.recording)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
