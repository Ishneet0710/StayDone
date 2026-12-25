"""Create verified after-hold labels. Never enumerate old test directories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from roboeval_guard import SOURCES, plan
from roboeval_replication import verify_trace
from roboeval_timing import Start, FORCED_TERMINATIONS, read_jsonl, replay_branch, write_json

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "protocol.json").read_text())
TARGETS = CONFIG["tasks"]


def grid(limit, guard):
    # All view timestamps are multiples of ten. Add the first such timestamp at/after the cue.
    return sorted({limit * k // 10 for k in (2, 3, 4, 5, 6, 8, 10)} | {10*((guard+9)//10)})


def location(task, split):
    if split in ("train", "calibration"):
        return Path(f"runs/roboeval-collection-{SOURCES[task][0]}.pbs201") / split
    if split != "fresh" or task not in TARGETS:
        raise ValueError(split)
    jobs = dict(row.split() for row in (HERE / "collection.tsv").read_text().splitlines())
    folder = Path("runs") / ("roboeval-pending-plan-study850-" + jobs[task])
    manifest = json.loads((folder / "manifest.json").read_text())
    if (manifest["family"] != task or manifest["split"] != "development"
            or manifest["scenes"] != list(range(8500000, 8500016))
            or (folder / "protocol.json").read_bytes() != (HERE / "protocol.json").read_bytes()):
        raise ValueError("Incorrect collection")
    return folder


def episodes(task, split):
    path = location(task, split)
    first, n = {"train": (8000000, 16), "calibration": (9000000, 6), "fresh": (8500000, 16)}[split]
    eps = sorted((ep for ep in read_jsonl(path / "episodes.jsonl") if ep["repeat"] == 0),
                 key=lambda ep: ep["seed"])
    if [ep["seed"] for ep in eps] != list(range(first, first+n)):
        raise ValueError(f"Unexpected scene list for {task} {split}")
    return eps


def create(env, task, split, ep):
    path = location(task, split)
    _, limit, timer = SOURCES[task]
    seed, c = ep["seed"], ep["cont"]
    tag = f"{task}_{seed}_r0"
    if (task, limit, tag) != (ep["family"], c["norm_steps"], c["tag"]):
        raise ValueError(tag)
    start = Start(task, split, seed, tag, str(path), limit, "", ep["termination"], c["init_hash"])
    with np.load(path / "trace" / (tag+".npz")) as f:
        actions, truth = f["actions"], f["succ"]
    if (len(actions) != len(truth) or not len(actions) or not np.isin(actions[:, 12:14], [0, 1]).all()
            or (len(actions) < limit and start.termination not in FORCED_TERMINATIONS)):
        raise ValueError(tag)
    if split == "fresh":
        with np.load(path / "plans" / (tag+".npz")) as p:
            verify_trace(start, actions, p["t"], p["K"], p["pending_actions"])
    commands = actions[:limit, 12:14].astype(int).tolist()
    rules = plan(commands, limit, timer)
    timeline = grid(limit, rules["guarded"])
    stops = set(timeline)
    if split == "fresh":
        if TARGETS[task][:2] != [limit, timer]:
            raise ValueError(task)
        rules["fixed"] = rules[TARGETS[task][2]]
        stops.update(rules.values())
    else:
        rules = {}
    holds = {}
    for t in sorted(stops):
        b = replay_branch(env, start, actions, truth, t, t)
        if (not b["prefix_exact"] or b["initial_fingerprint"] != c["init_hash"]
                or b["steps"] != min(t, len(actions)) or not b["forced_failure"] and
                (len(b["hold"]) != 100 or not b["checkpoint_fingerprint"])):
            raise ValueError(f"Mismatch {tag} {t} {b}")
        holds[str(t)] = b
    return dict(task=task, split=split, seed=seed, tag=tag, initial=c["init_hash"], limit=limit,
                termination=ep["termination"], timeline=timeline, rules=rules, holds=holds,
                commands=commands, predicates=c["succ"][:limit],
                trace_digest=hashlib.sha256(actions.tobytes()).hexdigest())


def main():
    import replay_lib
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=SOURCES)
    p.add_argument("phase", choices=("source", "fresh"))
    p.add_argument("shard", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    env = replay_lib.make_envs_factory()(args.task)
    for split in (("train", "calibration") if args.phase == "source" else ("fresh",)):
        for ep in episodes(args.task, split):
            if ep["seed"] % 2 == args.shard:
                out = args.out / (ep["cont"]["tag"]+".json")
                if out.exists():
                    raise FileExistsError(out)
                row = create(env, args.task, split, ep)
                write_json(out, row)
                print("Verified", row["tag"], len(row["holds"]), flush=True)


if __name__ == "__main__":
    main()
