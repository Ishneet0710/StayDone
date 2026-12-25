"""Measure a frozen source trigger on eight fresh genuine-chunk starts per task."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from roboeval_confirmed_trigger import FIRST_ALLOWED_FRACTION
from roboeval_timing import Start, TASKS, outcome_counts, read_jsonl, replay_branch, write_json, write_jsonl


FAMILIES = ("CubeHandover", "StackTwoBlocks")
SEEDS = range(8200000, 8200008)
THRESHOLD = 0.75390625


def starts(run, family):
    deadline, instruction = TASKS[family]
    episodes = read_jsonl(run / "episodes.jsonl")
    tags = [f"{family}_{seed}_r0" for seed in SEEDS]
    if sorted(row["cont"]["tag"] for row in episodes) != tags:
        raise ValueError(f"Expected exactly eight fresh development starts in {family}")
    for episode in sorted(episodes, key=lambda row: row["seed"]):
        cont = episode["cont"]
        if (episode["family"], cont["norm_steps"]) != (family, deadline):
            raise ValueError("The recorded task or deadline differs from the agreed split")
        yield Start(family, "development", episode["seed"], cont["tag"], str(run), deadline,
                    instruction, episode["termination"], cont["init_hash"])


def causal_clip_at_boundary(frames, steps, live_frame, boundary):
    prior = int(np.searchsorted(steps, boundary, side="left"))
    available = np.concatenate((frames[:prior], live_frame[None]))
    indices = np.rint(np.linspace(0, len(available) - 1, 8)).astype(int)
    return np.ascontiguousarray(available[indices].transpose(0, 2, 3, 1))


def score(run, family, checkpoint, source, *, early=False, scorer=None):
    from score import Scorer

    if family not in FAMILIES:
        raise ValueError(f"Unexpected development task: {family}")
    archived = json.loads(source.read_text())
    if archived["threshold"] != THRESHOLD or len(set(archived["calibration_tags"])) != 18:
        raise ValueError("Expected the frozen threshold from 18 source calibration starts")
    started = list(starts(run, family))
    floor = 0.0 if early else FIRST_ALLOWED_FRACTION
    config = {
        "threshold": THRESHOLD, "minimum_deadline_fraction": floor,
        "consecutive_readings": 2, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_calibration_tags": archived["calibration_tags"],
        "families": FAMILIES, "seeds_per_family": list(SEEDS), "frozen_before_scoring": True,
        "clip": "Eight samples from the ten-step observation history before t and the pre-execution view at t.",
        "fallback": "Hold at the normal deadline.",
    }
    if early:
        config["sensitivity"] = "No eligibility floor. First possible decision is the second policy boundary."
    lock = run / "locked_development.json"
    if lock.exists() and json.loads(lock.read_text()) != config:
        raise ValueError("Refusing to change the frozen decision protocol in an existing run")
    write_json(lock, config)
    decisions = []
    for start in started:
        with np.load(run / "plans" / f"{start.tag}.npz", allow_pickle=False) as plan:
            steps, intervals, live = plan["t"], plan["K"], plan["head"]
        eligible = np.flatnonzero((steps > 0) & (steps >= floor * start.deadline)
                                  & (steps + intervals <= start.deadline))
        decision = {"tag": start.tag, "trigger": "deadline_fallback", "t": start.deadline, "K": 0,
                    "score_calls": 0, "score_seconds": 0.0}
        if len(eligible):
            if eligible[0] == 0:
                raise ValueError("A positive-time decision needs a prior policy observation")
            with np.load(run / "frames" / f"{start.tag}.npz", allow_pickle=False) as video:
                frames, frame_steps = video["head"], video["t"]
            if scorer is None:
                scorer = Scorer(str(checkpoint))
            first = int(eligible[0]) - 1
            previous = None
            for index in range(first, int(eligible[-1]) + 1):
                step = int(steps[index])
                clock = time.perf_counter()
                clip = causal_clip_at_boundary(frames, frame_steps, live[index], step)
                current, _ = scorer(clip, start.instruction, f"{start.tag}:{step}")
                if not np.isfinite(current):
                    raise ValueError(f"Nonfinite boundary score for {start.tag} at step {step}")
                decision["score_seconds"] += time.perf_counter() - clock
                decision["score_calls"] += 1
                if previous is not None and min(previous, current) >= THRESHOLD:
                    decision.update(trigger="confirmed_robometer", t=step, K=int(intervals[index]))
                    break
                previous = current
        decisions.append(decision)
        print(f"{start.tag}: {decision['trigger']} t={decision['t']} K={decision['K']}", flush=True)
    write_jsonl(run / "decisions.jsonl", decisions)


def replay(run, family):
    import replay_lib

    started = list(starts(run, family))
    decisions = read_jsonl(run / "decisions.jsonl")
    if [row["tag"] for row in decisions] != [start.tag for start in started]:
        raise ValueError("The locked decisions do not cover the development starts")
    env = replay_lib.make_envs_factory()(family)
    pairs = []
    for start, decision in zip(started, decisions, strict=True):
        step, interval = decision["t"], decision["K"]
        with np.load(run / "trace" / f"{start.tag}.npz", allow_pickle=False) as trace:
            actions, reference = trace["actions"], trace["succ"]
        now = replay_branch(env, start, actions, reference, step, step, interval)
        wait = now
        pair = {**decision, "family": family, "deadline": start.deadline, "scene": start.seed,
                "pending_plan_available": bool(interval)}
        if interval:
            with np.load(run / "plans" / f"{start.tag}.npz", allow_pickle=False) as plan:
                matching = np.flatnonzero(plan["t"] == step)
                if len(matching) != 1 or step + interval > start.deadline:
                    raise ValueError(f"Invalid genuine planning boundary in {start.tag}")
                index = matching[0]
                if int(plan["K"][index]) != interval:
                    raise ValueError(f"Stored K differs from the locked decision in {start.tag}")
                pending = plan["pending_actions"][index]
                observation = plan["proprioception"][index]
                grippers = plan["grippers"][index]
                pair["request_seconds"] = float(plan["request_seconds"][index])
                pair["server_seconds"] = float(plan["server_inference_seconds"][index])
            issued = actions[step:step + interval]
            np.testing.assert_array_equal(pending[:len(issued)], issued)
            restored, _ = env.reset(seed=start.seed)
            for action in actions[:step]:
                restored, *_ = env.step(action)
            np.testing.assert_array_equal(observation, np.asarray(restored["proprioception"], np.float32))
            np.testing.assert_array_equal(grippers, np.asarray(restored["proprioception_grippers"], np.float32))
            wait_actions = actions.copy()
            wait_actions[step:step + len(issued)] = pending[:len(issued)]
            wait = replay_branch(env, start, wait_actions, reference, step + interval, step)
        exact = now["prefix_exact"] and wait["prefix_exact"] and now["checkpoint_fingerprint"] == wait["checkpoint_fingerprint"]
        pairs.append({**pair, "now": now, "wait": wait, "excluded": not exact})
    write_jsonl(run / "genuine_pairs.jsonl", pairs)
    valid = [pair for pair in pairs if not pair["excluded"]]
    both, now_only, wait_only, neither = outcome_counts(valid)
    write_json(run / "genuine_metrics.json", {
        "family": family, "planned": len(pairs), "valid": len(valid),
        "triggered": sum(bool(pair["K"]) for pair in valid),
        "both": both, "now_only": now_only, "wait_only": wait_only, "neither": neither,
        "common_endpoint_counts": outcome_counts(valid, "common_end"),
        "within_task_oracle_gain_over_fixed": min(now_only, wait_only) / len(valid) if valid else None,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("score", "replay"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.phase == "score":
        if args.source is None or args.checkpoint is None:
            parser.error("score requires the source calibration file and the frozen Robometer checkpoint")
        score(args.run, args.family, args.checkpoint, args.source)
    else:
        replay(args.run, args.family)
