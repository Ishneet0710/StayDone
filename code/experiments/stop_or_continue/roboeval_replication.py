"""Frozen fresh-development comparison of timers, cheap rules and Robometer."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from roboeval_pending_development import causal_clip_at_boundary
from roboeval_timing import (FORCED_TERMINATIONS, HOLD_STEPS, TASKS, Start, read_jsonl,
                             replay_branch, write_json, write_jsonl)

ROOT = Path(__file__).parent / "results/roboeval_replication_2026-12-14"
LOCK = "2aa299d3933ea6a07ac0da8380ac58e49c1cb9e5c2e441b4fb984cbebae96d92"
WAITS = ("now", "one", "two", "three")
RULES = ("timer", "shared", "release", "policy", *WAITS, "late_two", "deadline")


def protocol(path=ROOT / "protocol.json"):
    if hashlib.sha256(path.read_bytes()).hexdigest() != LOCK:
        raise ValueError("The frozen replication protocol changed")
    return json.loads(path.read_text())


def starts(run, config):
    manifest = json.loads((run / "manifest.json").read_text())
    family = manifest["family"]
    first = config["first_seed"]
    seeds = list(range(first, first + config["starts_per_task"]))
    if (family not in config["tasks"] or manifest["scenes"] != seeds
            or manifest["protocol"] != "replication" or manifest["split"] != "development"
            or manifest["repeats"] != 1 or manifest["policy_max_batch"] != 1
            or manifest["collection_horizon_multiplier"] != 1
            or manifest["roboeval_solution_git"] != "05b530d8c6e9686002136f94241d428d90ef78ca"
            or manifest["roboeval_policy_checkpoint"] != "2bc39d46f595713c9e2f97007b4267473c01ca14"
            or manifest["recorder_sha256"] != "59a879c9a7e3e1164a35e7bb2c730dbf86bbcd8be62209daf8720455f261d880"):
        raise ValueError("Collection differs from the replication plan")
    deadline, instruction = TASKS[family]
    episodes = sorted(read_jsonl(run / "episodes.jsonl"), key=lambda e: e["seed"])
    records = []
    for seed, ep in zip(seeds, episodes, strict=True):
        cont = ep["cont"]
        tag = f"{family}_{seed}_r0"
        if (ep["seed"] != seed or ep["family"] != family or ep["repeat"] != 0 or cont["tag"] != tag
                or deadline != config["deadline"] or cont["norm_steps"] != deadline
                or cont["max_steps"] != deadline or config["hold_steps"] != HOLD_STEPS):
            raise ValueError(f"Invalid episode for {tag}")
        records.append(Start(family, "development", seed, tag, str(run), deadline,
                             instruction, ep["termination"], cont["init_hash"]))
    return records


def release_step(actions, config):
    """Only previously issued binary commands may influence the release rule."""
    counts = np.zeros(2, dtype=int)
    for step, action in enumerate(actions, 1):
        closed = action[12:14] > 0.5
        if np.any((counts >= config["close_steps"]) & ~closed):
            return step
        counts = (counts + 1) * closed
    return None


def crossing(times, scores, cutoff, minimum=0):
    for i in range(1, len(scores)):
        if times[i] >= minimum and min(scores[i - 1], scores[i]) >= cutoff:
            return i
    return None


def wait_stop(times, lengths, index, chunks, limit):
    if index is None:
        return limit
    if chunks == 0:
        return int(times[index])
    final = index + chunks - 1
    if final >= len(times):
        return limit  # truncated by a forced failure or the normal budget
    return min(int(times[final] + lengths[final]), limit)


def decide(config, family, times, lengths, actions, policy, scores):
    limit = config["deadline"]
    score_times = times[:len(scores)]
    if np.any(times[:len(scores)] + lengths[:len(scores)] > limit):
        raise ValueError("Scored a boundary with no complete interval left")
    early = crossing(score_times, scores, config["robometer_threshold"])
    late = crossing(score_times, scores, config["robometer_threshold"], config["late_fraction"] * limit)
    event = release_step(actions, config)
    stops = dict(timer=config["tasks"][family], shared=config["shared_timer"], deadline=limit,
                 release=limit if event is None else min(event + config["settle_steps"], limit))
    policy_at = None
    if np.isfinite(policy).all():
        policy_at = crossing(times, policy, config["completion_threshold"])
        stops["policy"] = limit if policy_at is None else int(times[policy_at])
    elif not np.isnan(policy).all():
        raise ValueError("Inconsistent built-in completion scores")
    for n, name in enumerate(WAITS):
        stops[name] = wait_stop(times, lengths, early, n, limit)
    stops["late_two"] = wait_stop(times, lengths, late, 2, limit)
    return stops, dict(early=early, late=late, policy=policy_at, release=event)


def score(run, checkpoint, source):
    from score import Scorer

    config = protocol(run / "protocol.json")
    if hashlib.sha256(source.read_bytes()).hexdigest() != config["source_sha256"]:
        raise ValueError("Source calibration mismatch")
    records = starts(run, config)
    folder = run / "replication_scores"
    folder.mkdir(exist_ok=True)
    scorer = None
    for start in records:
        path = folder / (start.tag + ".json")
        if path.exists():
            continue
        with np.load(run / "plans" / (start.tag + ".npz")) as plan:
            times, lengths, images = plan["t"], plan["K"], plan["head"]
        with np.load(run / "frames" / (start.tag + ".npz")) as video:
            steps, history = video["t"], video["head"]
        scores, seconds = [], []
        for i, t in enumerate(times):
            if t + lengths[i] > start.deadline:
                break
            if scorer is None:
                before = time.perf_counter()
                scorer = Scorer(str(checkpoint))
                print("Robometer load seconds", time.perf_counter() - before, flush=True)
            before = time.perf_counter()
            clip = causal_clip_at_boundary(history, steps, images[i], int(t))
            value, _ = scorer(clip, start.instruction, f"{start.tag}:{t}")
            seconds.append(time.perf_counter() - before)
            if not np.isfinite(value):
                raise ValueError("Nonfinite score")
            scores.append(float(value))
            if crossing(times, scores, config["robometer_threshold"], config["late_fraction"] * start.deadline) is not None:
                break
        write_json(path, dict(tag=start.tag, times=times[:len(scores)].tolist(), scores=scores, seconds=seconds))
        print(start.tag, len(scores), "scores", flush=True)


def verify_trace(start, actions, times, lengths, pending):
    if (not len(times) or times[0] != 0 or np.any(lengths <= 0)
            or not np.array_equal(times[1:], times[:-1] + lengths[:-1])
            or times[-1] >= len(actions) or times[-1] + lengths[-1] < len(actions)
            or (len(actions) != start.deadline and start.termination not in FORCED_TERMINATIONS)):
        raise ValueError(f"Incomplete plan coverage for {start.tag}")
    for t, k, plan in zip(times, lengths, pending, strict=True):
        executed = actions[t:t + k]
        np.testing.assert_array_equal(plan[:len(executed)], executed)


def costs(name, branch, triggers, times, requests, score_seconds, config):
    """Count the pending call even if the robot immediately stops."""
    stop = branch["steps"]
    calls = int(np.searchsorted(times, stop, side="left"))
    score_first = score_end = 0
    if name in WAITS or name == "late_two":
        index = triggers["late" if name == "late_two" else "early"]
        score_end = len(score_seconds) if index is None else index + 1
        if name == "late_two":
            first = int(np.searchsorted(times, config["late_fraction"] * config["deadline"]))
            score_first = max(0, first - 1) if first < len(times) else score_end
        calls = max(calls, score_end)
    if name == "policy" and triggers["policy"] is not None:
        calls = max(calls, triggers["policy"] + 1)
    return dict(requests=calls, request_s=float(sum(requests[:calls])),
                scores=score_end - score_first, score_s=sum(score_seconds[score_first:score_end]))


def evaluate(env, start):
    run = Path(start.directory)
    config = protocol(run / "protocol.json")
    with np.load(run / "plans" / (start.tag + ".npz")) as plan:
        times, lengths, pending = plan["t"], plan["K"], plan["pending_actions"]
        requests, policy = plan["request_seconds"], plan["completion_pred"]
        states, grips = plan["proprioception"], plan["grippers"]
    with np.load(run / "trace" / (start.tag + ".npz")) as trace:
        actions, reference = trace["actions"], trace["succ"]
    verify_trace(start, actions, times, lengths, pending)
    evidence = json.loads((run / "replication_scores" / (start.tag + ".json")).read_text())
    scores = evidence["scores"]
    if (evidence["tag"] != start.tag or evidence["times"] != times[:len(scores)].tolist()
            or len(scores) != len(evidence["seconds"])):
        raise ValueError("Scoring evidence mismatch")
    stops, triggers = decide(config, start.family, times, lengths, actions, policy, scores)
    if triggers["late"] is None and len(scores) != int(sum(times + lengths <= start.deadline)):
        raise ValueError("Premature end of scoring")
    # Check the exact robot state at each chosen policy boundary.
    indices = {triggers[k] for k in ("early", "late", "policy")} - {None}
    if indices:
        obs, _ = env.reset(seed=start.seed)
        for t in range(int(max(times[i] for i in indices)) + 1):
            if t:
                obs, *_ = env.step(actions[t - 1])
            for i in indices:
                if times[i] == t:
                    np.testing.assert_array_equal(states[i], np.asarray(obs["proprioception"], np.float32))
                    np.testing.assert_array_equal(grips[i], np.asarray(obs["proprioception_grippers"], np.float32))
    results, cache = {}, {}
    for key, stop in stops.items():
        checkpoint = stops["now"] if key in WAITS else stop
        extra = stops["three"] - stop if key in WAITS else 0
        request = (stop, checkpoint, extra)
        if request not in cache:
            cache[request] = replay_branch(env, start, actions, reference, *request)
        b = cache[request]
        if not b["prefix_exact"]:
            raise ValueError(f"Replay failed for {start.tag} {key}")
        results[key] = {**b, **costs(key, b, triggers, times, requests, evidence["seconds"], config)}
    if len({results[key]["checkpoint_fingerprint"] for key in WAITS}) != 1:
        raise ValueError(f"Fork mismatch in {start.tag}")
    return dict(tag=start.tag, triggers=triggers, results=results, times=times.tolist(), lengths=lengths.tolist(),
                policy=policy.tolist() if "policy" in stops else None, score_trace=evidence,
                requests=requests.tolist(), gripper_commands=actions[:, 12:14].astype(int).tolist())


def replay_group(records):
    import replay_lib

    env = replay_lib.make_envs_factory()(records[0].family)
    for start in records:
        path = Path(start.directory) / "replication_rows" / (start.tag + ".json")
        if not path.exists():
            write_json(path, evaluate(env, start))
            print("Verified", start.tag, flush=True)


def replay(run, workers):
    records = starts(run, protocol(run / "protocol.json"))
    folder = run / "replication_rows"
    folder.mkdir(exist_ok=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        pool.map(replay_group, [records[i::workers] for i in range(min(workers, len(records)))])
    write_jsonl(run / "replication.jsonl", [json.loads((folder / (s.tag + ".json")).read_text()) for s in records])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("score", "replay"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.phase == "score":
        score(args.run, args.checkpoint, args.source)
    else:
        replay(args.run, args.workers)
