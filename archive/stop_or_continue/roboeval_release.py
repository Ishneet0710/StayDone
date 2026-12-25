"""Evaluate a fixed two-hand release rule. No task, image or reward input to the rule."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from roboeval_pending_development import causal_clip_at_boundary
from roboeval_replication import verify_trace, wait_stop
from roboeval_timing import (FORCED_TERMINATIONS, HOLD_STEPS, Start, TASKS, read_jsonl,
                             replay_branch, write_json, write_jsonl)


ROOT = Path(__file__).parent / "results/release_history_2026-12-14"
DIGEST = "05cdd5d40394e96f74da78c848d7e7b00ff894c883bc5a8604d7f807f9c05c2b"
EARLY = 0.75390625


def protocol(path=ROOT / "protocol.json"):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Release protocol changed")
    return json.loads(path.read_text())


def events(commands, cfg):
    """Emit causal candidates with the length of each close streak before the opening."""
    streak = [0, 0]
    for step, pair in enumerate(commands, start=1):
        for hand, closed in enumerate(pair):
            if closed or streak[hand] < cfg["close_steps"]:
                continue
            other = 1 - hand
            both_open = not pair[other]
            lead = streak[hand] - streak[other]
            yield dict(step=step, hand=hand, prior=streak[hand], other_prior=streak[other],
                       both_open=both_open, accept=both_open or lead >= cfg["gap_steps"])
        streak = [n + 1 if closed else 0 for n, closed in zip(streak, pair, strict=True)]


def select(commands, cfg, limit):
    # All four signals observe the same command stream. Once a rule fires its choice is fixed.
    triggers = dict(first=None, floor=None, both=None, history=None)
    for event in events(commands[:limit], cfg):
        t = event["step"]
        active = dict(first=True, floor=t >= cfg["floor"], both=event["both_open"], history=event["accept"])
        for name, allowed in active.items():
            if allowed and triggers[name] is None:
                triggers[name] = t
    stops = {k: limit if t is None else min(limit, t + cfg["settle"]) for k, t in triggers.items()}
    stops["immediate"] = triggers["history"] or limit
    stops.update(timer=cfg["timer"], deadline=limit)
    return triggers, stops


def records(path, family, cfg):
    fresh = family in cfg["fresh"]
    first = cfg["start"] if fresh else 8000000
    deadline = cfg["fresh"][family] if fresh else cfg["archive"][family][1]
    seeds = list(range(first, first + cfg["count"]))
    if fresh:
        protocol(path / "protocol.json")
        manifest = json.loads((path / "manifest.json").read_text())
        if (manifest["scenes"] != seeds or manifest["family"] != family
                or manifest["protocol"] != "release_history" or manifest["split"] != "development"
                or manifest["repeats"] != 1 or manifest["policy_max_batch"] != 1
                or manifest["collection_horizon_multiplier"] != 1
                or manifest["roboeval_solution_git"] != "05b530d8c6e9686002136f94241d428d90ef78ca"
                or manifest["roboeval_policy_checkpoint"] != "2bc39d46f595713c9e2f97007b4267473c01ca14"):
            raise ValueError("Unexpected collection manifest")
    episodes = sorted(read_jsonl(path / "episodes.jsonl"), key=lambda e: e["seed"])
    rows = []
    for seed, ep in zip(seeds, episodes, strict=True):
        tag = f"{family}_{seed}_r0"
        meta = ep["cont"]
        if (ep["family"] != family or ep["seed"] != seed or ep["repeat"] != 0 or meta["tag"] != tag
                or meta["norm_steps"] != deadline or cfg["hold"] != HOLD_STEPS
                or (fresh and meta["max_steps"] != deadline)):
            raise ValueError(f"Bad record for {tag}")
        rows.append(Start(family, "development" if fresh else "train", seed, tag, str(path), deadline,
                          TASKS[family][1] if fresh else "", ep["termination"], meta["init_hash"]))
    return rows


def score(run, checkpoint):
    from score import Scorer

    family = json.loads((run / "manifest.json").read_text())["family"]
    cfg = protocol()
    folder = run / "event_scores"
    folder.mkdir(exist_ok=True)
    scorer = None
    for start in records(run, family, cfg):
        file = folder / (start.tag + ".json")
        if file.exists():
            continue
        with np.load(run / "plans" / (start.tag + ".npz")) as plan:
            times, lengths, live = plan["t"], plan["K"], plan["head"]
        with np.load(run / "frames" / (start.tag + ".npz")) as video:
            steps, history = video["t"], video["head"]
        values = []
        for i, t in enumerate(times):
            if t + lengths[i] > start.deadline:
                break
            if scorer is None:
                scorer = Scorer(str(checkpoint))
            before = time.perf_counter()
            clip = causal_clip_at_boundary(history, steps, live[i], int(t))
            value, _ = scorer(clip, start.instruction, f"{start.tag}:{t}")
            values.append([int(t), float(value), time.perf_counter() - before])
            if i and min(value, values[-2][1]) >= EARLY:
                break
        write_json(file, values)
        print(start.tag, len(values), "readings", flush=True)


def robometer(start, actions):
    run = Path(start.directory)
    values = json.loads((run / "event_scores" / (start.tag + ".json")).read_text())
    with np.load(run / "plans" / (start.tag + ".npz")) as plan:
        times, lengths = plan["t"], plan["K"]
        verify_trace(start, actions, times, lengths, plan["pending_actions"])
        requests = plan["request_seconds"].tolist()
    if [r[0] for r in values] != times[:len(values)].tolist():
        raise ValueError("Mismatched Robometer times")
    index = next((i for i in range(1, len(values)) if min(values[i][1], values[i-1][1]) >= EARLY), None)
    if index is None and len(values) != sum(times + lengths <= start.deadline):
        raise ValueError("Incomplete scoring")
    stop = wait_stop(times, lengths, index, 2, start.deadline)
    return stop, dict(values=values, times=times.tolist(), lengths=lengths.tolist(), requests=requests,
                      trigger=None if index is None else int(times[index]))


def evaluate(env, start, cfg):
    with np.load(Path(start.directory) / "trace" / (start.tag + ".npz")) as trace:
        actions, reference = trace["actions"], trace["succ"]
    if (len(reference) != len(actions) or (len(actions) < start.deadline and start.termination not in FORCED_TERMINATIONS)
            or not np.isin(actions[:, 12:14], (0, 1)).all()):
        raise ValueError(f"Invalid trace for {start.tag}")
    commands = actions[:start.deadline, 12:14].astype(int).tolist()
    triggers, stops = select(commands, cfg, start.deadline)
    judge = None
    if start.family in cfg["fresh"]:
        stops["per_task"] = stops["first"] if start.family == "CubeHandover" else cfg["timer"]
        stops["robometer"], judge = robometer(start, actions)
    else:
        stops["historical"] = cfg["archive"][start.family][2]
    holds = {}
    for stop in sorted(set(stops.values())):
        branch = replay_branch(env, start, actions, reference, stop, stop)
        if not branch["prefix_exact"]:
            raise ValueError(f"Unverified replay for {start.tag} at {stop}")
        holds[str(stop)] = branch
    changes = [[i + 1, pair] for i, pair in enumerate(commands) if not i or pair != commands[i - 1]]
    return dict(tag=start.tag, triggers=triggers, stops=stops, holds=holds, judge=judge, changes=changes,
                count=len(commands), seed=start.seed, family=start.family)


def replay_group(args):
    import replay_lib

    records_, output = args
    cfg = protocol()
    get_env = replay_lib.make_envs_factory()
    for start in records_:
        target = output / "rows" / (start.tag + ".json")
        if not target.exists():
            write_json(target, evaluate(get_env(start.family), start, cfg))
            print("Verified", start.tag, flush=True)


def replay(run, archive, workers):
    cfg = protocol()
    (run / "rows").mkdir(exist_ok=True)
    if archive:
        collections = {f: Path.cwd() / "runs" / f"roboeval-collection-{v[0]}.pbs201/train"
                       for f, v in cfg["archive"].items()}
    else:
        collections = {json.loads((run / "manifest.json").read_text())["family"]: run}
    cases = []
    for family, path in collections.items():
        cases.extend(records(path, family, cfg))
        if archive:
            write_jsonl(run / f"{family}_episodes.jsonl", read_jsonl(path / "episodes.jsonl"))
    with mp.get_context("spawn").Pool(workers) as pool:
        pool.map(replay_group, [(cases[i::workers], run) for i in range(min(workers, len(cases)))])
    write_jsonl(run / "release.jsonl", [json.loads((run / "rows" / (s.tag + ".json")).read_text()) for s in cases])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("replay", "score", "archive"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.phase == "score":
        score(args.run, args.checkpoint)
    else:
        replay(args.run, args.phase == "archive", args.workers)
