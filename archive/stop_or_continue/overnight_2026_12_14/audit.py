"""Check manifest provenance and compare resets against earlier development data."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from study import load_rows, points
from holds import HERE
from roboeval_timing import read_jsonl, write_json


def audit(root, visual=True):
    tasks = dict(r.split() for r in (HERE/"collection.tsv").read_text().splitlines())
    rows = load_rows(root)
    summary = {}
    prior = HERE.parent/"results"
    for task,job in tasks.items():
        run = root/("roboeval-pending-plan-study850-"+job)
        manifest = json.loads((run/"manifest.json").read_text())
        expected = dict(family=task, job=job, split="development", protocol="study850",
                        collection_horizon_multiplier=1, policy_max_batch=1, repeats=1,
                        scenes=list(range(8500000,8500016)),
                        roboeval_solution_git="05b530d8c6e9686002136f94241d428d90ef78ca",
                        roboeval_policy_checkpoint="2bc39d46f595713c9e2f97007b4267473c01ca14",
                        recorder_sha256=hashlib.sha256((HERE.parent/"roboeval_plan_log.py").read_bytes()).hexdigest())
        if any(manifest[k]!=v for k,v in expected.items()):
            raise ValueError(f"Provenance mismatch {task}")
        fresh = [r for r in rows if r["task"]==task and r["split"]=="fresh"]
        hashes = {r["initial"] for r in fresh}
        if task in ("CubeHandover","StackTwoBlocks"):
            for folder in ("roboeval_replication_2026-12-14","release_history_2026-12-14",
                           "roboeval_timing_2026-12-14/genuine-chunk-development"):
                before = read_jsonl(prior/folder/task/"episodes.jsonl")
                if hashes & {r["cont"]["init_hash"] for r in before}:
                    raise ValueError("Overlap with previous development")
        summary[task] = dict(scenes=len(fresh),distinct_reset_hashes=len(hashes),
                             includes_object=(task!="LiftTray"),gpu=manifest["gpu"])
    by_split = {}
    for split in ("train","calibration","fresh"):
        batch = [r for r in rows if r["split"]==split]
        branches = [h for r in batch for h in r["holds"].values()]
        observations = [p for p in points(batch) if p["grid"]]
        by_split[split] = dict(scenes=len(batch), verified=len(branches),
                               forced_branches=sum(b["forced_failure"] for b in branches),
                               valid_grid=len(observations),
                               labels=dict(Counter(f"{p['now']}->{p['held']}" for p in observations)))
    report = dict(tasks=summary, splits=by_split)
    if visual:
        folder = root/("sd850-learn-"+(HERE/"learn.id").read_text().strip())
        hashes = json.loads((folder/"examples.json").read_text())["camera_hash"]
        if set(hashes) != {r["tag"] for r in rows} or len(set(hashes.values())) != len(rows):
            raise ValueError("Repeated or missing first multi-camera snapshot")
        report["unique_step_10_images"] = len(hashes)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--no-learned",action="store_true")
    args = p.parse_args()
    rep = audit(args.runs, not args.no_learned)
    write_json(args.output,rep)
    print(json.dumps(rep,indent=2))
