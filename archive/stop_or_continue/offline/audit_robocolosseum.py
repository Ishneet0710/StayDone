"""Inventory public RoboColosseum YAM trials and stage a small visual audit."""

import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from statistics import median
import urllib.parse
import urllib.request


DATASET = "RoboColosseum/RoboColosseum-25K"
REVISION = "92ce78c1e34068547a8a7759736671081373316b"
HOST = "https://huggingface.co"
GROUPS = {
    "cups-pi05": ("development", "Stack the cups."),
    "drawer-pi05": ("development", "Put the cup into the drawer and close it completely."),
    "drawer-molmoact2": ("locked_policy_test", None),
}


def inventory(group, revision):
    directory = f"fine-tune/bimanual-yam-{group}-evals"
    url = f"{HOST}/api/datasets/{DATASET}/tree/{revision}/{directory}?recursive=true"
    entries = {}
    while url:
        with urllib.request.urlopen(url, timeout=30) as response:
            for row in json.load(response):
                if row["type"] == "file":
                    entries[row["path"]] = int(row["size"])
            match = re.search(r'<([^>]+)>; rel="next"', response.headers.get("Link", ""))
            url = urllib.parse.urljoin(url, match[1]) if match else None
    return entries


def fetch(path, size, destination, revision):
    if destination.is_file() and destination.stat().st_size == size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HOST}/datasets/{DATASET}/resolve/{revision}/{urllib.parse.quote(path, safe='/')}"
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as file:
        shutil.copyfileobj(response, file)
    if temporary.stat().st_size != size:
        raise IOError(f"Unexpected file size for {path}")
    temporary.replace(destination)
    return destination


def single_path(entries, filename):
    paths = [path for path in entries if PurePosixPath(path).name == filename]
    if len(paths) != 1:
        raise ValueError(f"Expected one {filename}, found {len(paths)}")
    return paths[0]


def join_trials(annotations, logs, entries, run, group, instruction):
    by_trial = {int(row["episode"]): row for row in logs}
    annotations = annotations["episodes"]
    annotated_trials = {int(row["episode"]) for row in annotations}
    if len(annotated_trials) != len(annotations) or len(by_trial) != len(logs) or by_trial.keys() != annotated_trials:
        raise ValueError(f"Trial identifiers are inconsistent in {group}")
    trials = []
    for row in annotations:
        episode = int(row["episode"])
        log = by_trial[episode]
        if (row["video"], row["n_frames"]) != (log["video"], log["n_frames"]):
            raise ValueError(f"Video metadata differs for {group} episode {episode}")
        composite = f"{run}/{row['video']}"
        top = f"{composite.removesuffix('.mp4')}_top.mp4"
        if top not in entries or composite not in entries:
            raise FileNotFoundError(f"Missing footage for {group} episode {episode}")
        trials.append({
            "id": f"{group}-{episode:03d}", "group": group, "episode": episode, "split": "development",
            "instruction": instruction, "human_outcome": row["outcome"], "human_score": row["score"],
            "human_annotated": row["annotated"], "log_outcome": log["outcome"], "frames": log["n_frames"],
            "duration_s": log["duration_s"], "composite": composite, "top": top,
        })
    return sorted(trials, key=lambda trial: trial["episode"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--preview", action="store_true", help="Fetch four selected recordings per development group")
    parser.add_argument("--all-development", action="store_true", help="Fetch every development top-camera recording")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": DATASET, "revision": args.revision, "groups": {}, "preview": []}
    development = []
    for group, (role, instruction) in GROUPS.items():
        entries = inventory(group, args.revision)
        # Read only file existence for the locked policy group.
        trial_count = sum(bool(re.search(r"/videos/episode_\d+_[a-z]+_top\.mp4$", path)) for path in entries)
        group_summary = {"role": role, "top_camera_trials": trial_count}
        summary["groups"][group] = group_summary
        if role != "development":
            continue

        folder = args.output / group
        files = {}
        log_path = single_path(entries, "episode_logs.json")
        run = str(PurePosixPath(log_path).parent)
        for name in ("episode_logs.json", "log.jsonl", "info.json"):
            path = single_path(entries, name)
            files[name] = fetch(path, entries[path], folder / name, args.revision)
        annotations = json.loads(files["episode_logs.json"].read_text())
        logs = [json.loads(line) for line in files["log.jsonl"].read_text().splitlines()]
        schema = json.loads(files["info.json"].read_text())
        trials = join_trials(annotations, logs, entries, run, group, instruction)
        if len(trials) != trial_count:
            raise ValueError(f"Top-camera inventory and joined episode count differ for {group}")
        development.extend(trials)
        durations = [trial["duration_s"] for trial in trials]
        group_summary.update(
            annotated_trials=sum(trial["human_annotated"] for trial in trials),
            human_outcomes=dict(Counter(trial["human_outcome"] for trial in trials)),
            outcome_disagreements=sum(trial["human_outcome"] != trial["log_outcome"] for trial in trials),
            duration_s={"min": min(durations), "median": median(durations), "max": max(durations)},
            recorded_fps=schema["fps"], state_shape=schema["features"]["observation.state"]["shape"],
            action_shape=schema["features"]["action"]["shape"],
        )
        if args.preview:
            unsuccessful = [trial for trial in trials if trial["human_annotated"] and trial["human_outcome"] != "success"][:2]
            successful = [trial for trial in trials if trial["human_annotated"] and trial["human_outcome"] == "success"]
            for trial in sorted(unsuccessful + successful[:4 - len(unsuccessful)], key=lambda item: item["episode"]):
                for view in ("top", "composite"):
                    path = trial[view]
                    destination = args.output / "recordings" / f"{trial['id']}-{view}.mp4"
                    fetch(path, entries[path], destination, args.revision)
                summary["preview"].append(trial["id"])
        if args.all_development:
            for trial in trials:
                path = trial["top"]
                fetch(path, entries[path], args.output / "recordings" / f"{trial['id']}-top.mp4", args.revision)
    (args.output / "development_trials.jsonl").write_text("".join(json.dumps(row) + "\n" for row in development))
    (args.output / "inventory.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
