"""Inspect gripper cues in two π0.5 development groups. Does not run a controller."""
import argparse
import csv
import json
import statistics
import subprocess
from pathlib import Path

from audit_robocolosseum import REVISION, fetch, inventory

GROUPS = {"cups": "20261008_140024_PI05", "drawer": "20261007_204204_PI05"}
FPS = 30


def first_open(commands, low=0.2, high=0.8, streak=3):
    """Both arms must have issued a close streak since the start, then be open together."""
    seen = [False, False]
    run = [0, 0]
    for i, pair in enumerate(commands):
        for arm, x in enumerate(pair):
            run[arm] = run[arm] + 1 if x <= low else 0
            seen[arm] |= run[arm] >= streak
        if all(seen) and min(pair) >= high:
            return i
    return None


def right_reopen(commands, at, low=0.2, high=0.8, streak=3):
    """Post-hoc control. A second right-hand cycle after the two-hand cue."""
    if at is None:
        return None
    run = 0
    armed = False
    for i in range(at+1, len(commands)):
        right = commands[i][1]
        run = run + 1 if right <= low else 0
        armed |= run >= streak
        if armed and right >= high:
            return i
    return None


def inspect(task, cache):
    import duckdb
    meta = duckdb.read_parquet(str(cache / f"{task}-meta.parquet"))
    data = duckdb.read_parquet(str(cache / f"{task}.parquet"))
    episodes = meta.order("episode_index").project(
        'episode_index, dataset_from_index, dataset_to_index, length, '
        '"videos/observation.images.top/from_timestamp", "videos/observation.images.top/to_timestamp"'
    ).fetchall()
    rows = data.order('"index"').project(
        '"index", episode_index, frame_index, timestamp, action[7], action[14]'
    ).fetchall()
    if len(episodes) != 25 or episodes[-1][2] != len(rows):
        raise ValueError("Development split changed")
    previous = 0
    for i, (ep, start, end, size, t0, t1) in enumerate(episodes):
        if (ep, start, end-start, round(t0*FPS), round(t1*FPS)) != (i, previous, size, start, end):
            raise ValueError((task, ep, "video boundary mismatch"))
        commands = []
        for j, (idx, eid, frame, time, left, right) in enumerate(rows[start:end]):
            if (idx, eid, frame, round(time*FPS)) != (start+j, ep, j, j):
                raise ValueError((task, ep, "timestamp mismatch"))
            commands.append((left, right))
        at = first_open(commands)
        second = right_reopen(commands, at)
        yield dict(task=task, episode_index=ep, frames=size, cue=at, cue_global=None if at is None else start+at,
                   remaining_s=None if at is None else round((size-1-at)/FPS, 3),
                   second=second, second_global=None if second is None else start+second,
                   gap_s=None if second is None else round((second-at)/FPS, 3),
                   remaining_second_s=None if second is None else round((size-1-second)/FPS, 3),
                   loose=first_open(commands, .3, .7), strict=first_open(commands, .1, .9))
        previous = end


def frames(task, cache, trials, key):
    """Export only the native top frames at the command cue for offline review."""
    video = cache / f"{task}-top.mp4"
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=nb_frames,r_frame_rate", "-of", "json", str(video)
    ]))["streams"][0]
    if info["r_frame_rate"] != "30/1" or int(info["nb_frames"]) != sum(t["frames"] for t in trials):
        raise ValueError("Unexpected video timing")
    hits = [t for t in trials if t[key] is not None]
    if not hits:
        return
    select = "+".join(f'eq(n,{t[key+"_global"]})' for t in hits)
    out = cache / f"{task}-{key}-frames"
    out.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", f"select='{select}'",
                    "-fps_mode", "vfr", "-start_number", "0", str(out / "sample-%03d.png")], check=True)
    for k, t in enumerate(hits):
        (out / f"sample-{k:03d}.png").replace(out / f'ep-{t["episode_index"]:02d}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--frames", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    results = []
    for task, run in GROUPS.items():
        if not args.offline:
            group = f"{task}-pi05"
            entries = inventory(group, REVISION)
            paths = {".parquet": "data/chunk-000/file-000.parquet",
                     "-meta.parquet": "meta/episodes/chunk-000/file-000.parquet"}
            if args.frames:
                paths["-top.mp4"] = "videos/observation.images.top/chunk-000/file-000.mp4"
            for suffix, rel in paths.items():
                path = f"fine-tune/bimanual-yam-{group}-evals/{run}/dataset/{rel}"
                fetch(path, entries[path], args.cache / (task+suffix), REVISION)
        trials = list(inspect(task, args.cache))
        if args.frames:
            for key in ("cue", "second"):
                frames(task, args.cache, trials, key)
        remaining = [t["remaining_s"] for t in trials if t["cue"] is not None]
        print(task, {k: sum(t[k] is not None for t in trials) for k in ("cue", "loose", "strict", "second")},
              "median remaining seconds", statistics.median(remaining) if remaining else None)
        results.extend(trials)
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
