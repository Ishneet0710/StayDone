"""Extract eight-frame causal top-camera prefixes for the existing reward scorers."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np


IMAGE_SIZE = 224
CLIP_LENGTH = 8


def sampled_frames(stop):
    return np.rint(np.linspace(0, stop, CLIP_LENGTH)).astype(int).tolist()


def video_metadata(path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,nb_frames",
        "-of", "json", str(path),
    ])
    video = json.loads(output)["streams"][0]
    return int(video["nb_frames"]), Fraction(video["avg_frame_rate"])


def decode(path, indices):
    select = "+".join(f"eq(n,{frame})" for frame in indices)
    filters = (f"select='{select}',scale={IMAGE_SIZE}:{IMAGE_SIZE}:force_original_aspect_ratio=decrease,"
               f"pad={IMAGE_SIZE}:{IMAGE_SIZE}:(ow-iw)/2:(oh-ih)/2,format=rgb24")
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-map", "0:v:0", "-vf", filters,
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ])
    pixels = np.frombuffer(data, dtype=np.uint8)
    expected = len(indices) * IMAGE_SIZE * IMAGE_SIZE * 3
    if pixels.size != expected:
        raise ValueError(f"Decoded {pixels.size} bytes for {path}, expected {expected}")
    return pixels.reshape(len(indices), IMAGE_SIZE, IMAGE_SIZE, 3)


def create_prefixes(path, trial, interval, destination):
    frames, fps = video_metadata(path)
    if frames < 2 or frames != trial["frames"] or fps <= 0:
        raise ValueError(f"Unexpected captured frame count or rate for {path}: {frames} at {fps}")
    stride = max(1, round(interval * fps))
    stops = sorted(set(range(stride, frames, stride)) | {frames - 1})
    per_stop = [sampled_frames(step) for step in stops]
    needed = sorted({frame for indices in per_stop for frame in indices})
    lookup = {frame: index for index, frame in enumerate(needed)}
    pixels = decode(path, needed)
    clips = pixels[[[lookup[frame] for frame in indices] for indices in per_stop]]
    records = [
        {"episode": trial["id"], "step": step, "split": trial["split"], "instruction": trial["instruction"],
         "frame_indices": indices, "video_time_s": float(step / fps), "complete_capture": step == frames - 1}
        for step, indices in zip(stops, per_stop, strict=True)
    ]
    temporary = destination.with_suffix(".npz.part")
    with temporary.open("wb") as file:
        np.savez_compressed(file, records=json.dumps(records), clips=clips)
    temporary.replace(destination)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True, help="Directory from audit_robocolosseum.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=Fraction, default=Fraction(2), metavar="SECONDS")
    args = parser.parse_args()
    if args.interval_seconds <= 0:
        parser.error("The checkpoint interval must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (args.audit / "development_trials.jsonl").read_text().splitlines()]
    trials = {row["id"]: row for row in rows}
    if len(trials) != len(rows):
        raise ValueError("Duplicate development trial identifiers")
    videos = sorted((args.audit / "recordings").glob("*-top.mp4"))
    if not videos:
        raise FileNotFoundError("No top-camera development recordings staged for preprocessing")
    for video in videos:
        name = video.stem.removesuffix("-top")
        count = create_prefixes(video, trials[name], args.interval_seconds, args.output / f"{name}.npz")
        print(f"{name}: {count} causal checkpoints", flush=True)


if __name__ == "__main__":
    main()
