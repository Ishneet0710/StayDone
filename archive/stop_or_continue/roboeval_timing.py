"""A causal ten-step timing diagnostic on the recorded RoboEval policy trajectories."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np


STEPS_PER_SECOND = 20
INTERVAL_STEPS = 10
HOLD_STEPS = 100
TARGET_STOP_FRACTION = 0.60
TASKS = {
    "CubeHandover": (400, "Pass a cube between the robot's two arms."),
    "StackTwoBlocks": (400, "Manipulate two cubes placed on the table so that they are stacked."),
    "LiftTray": (200, "Grasp the breakfast tray with the two grippers and lift it clear of the source table."),
}
FORCED_TERMINATIONS = {"fail", "unhealthy", "timeout"}


@dataclass(frozen=True)
class Start:
    family: str
    split: str
    seed: int
    tag: str
    directory: str
    deadline: int
    instruction: str
    termination: str
    initial_fingerprint: str


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, payload):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def write_jsonl(path, rows):
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def create_split(runs, jobs, output):
    import csv

    with jobs.open() as stream:
        collectors = {row["family"]: row["collector"] for row in csv.DictReader(stream, delimiter="\t")}
    starts = []
    for family, (deadline, instruction) in TASKS.items():
        for source_split, split, seed_start, count in (
            ("train", "development", 8000000, 16), ("calibration", "calibration", 9000000, 6)
        ):
            directory = runs / f"roboeval-collection-{collectors[family]}" / source_split
            episodes = {row["cont"]["tag"]: row for row in read_jsonl(directory / "episodes.jsonl") if "cont" in row}
            for seed in range(seed_start, seed_start + count):
                tag = f"{family}_{seed}_r0"
                if tag not in episodes:
                    raise ValueError(f"Missing planned start {tag} in {directory}")
                row = episodes[tag]
                if int(row["cont"]["norm_steps"]) != deadline:
                    raise ValueError(f"Recorded deadline differs for {tag}")
                starts.append(Start(family, split, seed, tag, str(directory.resolve()), deadline, instruction,
                                    row["termination"], row["cont"]["init_hash"]))
    output.mkdir(parents=True, exist_ok=True)
    config = output / "split_ids.jsonl"
    payload = [asdict(start) for start in starts]
    if config.exists() and read_jsonl(config) != payload:
        raise ValueError("The existing output directory has a different split")
    write_jsonl(config, payload)
    print(f"Locked {len(starts)} starts from the train and calibration folders", flush=True)


def causal_clip(frames, steps, decision, n_frames=8):
    stop = np.searchsorted(steps, decision, side="right")
    if not stop or steps[stop - 1] != decision:
        raise ValueError(f"Missing boundary camera frame at {decision}")
    indices = np.rint(np.linspace(0, stop - 1, n_frames)).astype(int)
    return np.ascontiguousarray(frames[indices].transpose(0, 2, 3, 1))


def choose_trigger(steps, scores, threshold, deadline, interval=INTERVAL_STEPS):
    """Select from causal scores and the fixed deadline, without using eventual trace length."""
    for step, score in zip(steps, scores, strict=True):
        if 0 < step <= deadline - interval and score >= threshold:
            return int(step)
    return None


def score_starts(output, checkpoint, shard_id=0, shards=1):
    import torch
    from score import Scorer

    starts = [Start(**row) for row in read_jsonl(output / "split_ids.jsonl")]
    directory = output / "scores"
    directory.mkdir(exist_ok=True)
    scorer = None
    for start in starts[shard_id::shards]:
        target = directory / f"{start.tag}.npz"
        if target.is_file():
            continue
        source = Path(start.directory) / "frames" / f"{start.tag}.npz"
        trace = Path(start.directory) / "trace" / f"{start.tag}.npz"
        if source.is_file():
            with np.load(source, allow_pickle=False) as data:
                steps = data["t"]
                frames = data["head"] if len(steps) else np.empty((0, 3, 0, 0), np.uint8)
        else:
            with np.load(trace, allow_pickle=False) as data:
                if start.termination not in FORCED_TERMINATIONS or len(data["succ"]) >= INTERVAL_STEPS:
                    raise FileNotFoundError(source)
            steps, frames = np.empty(0, np.int64), np.empty((0, 3, 0, 0), np.uint8)
        if (steps.ndim != 1 or len(steps) != len(frames) or not np.array_equal(
                steps, np.arange(INTERVAL_STEPS, INTERVAL_STEPS * (len(steps) + 1), INTERVAL_STEPS))
                or frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != np.uint8):
            raise ValueError(f"Unexpected ten-step camera recording for {start.tag}")
        scores, features, seconds = [], [], []
        candidates = steps[steps + INTERVAL_STEPS <= start.deadline]
        if len(candidates) and scorer is None:
            scorer = Scorer(checkpoint)
        for step in candidates:
            begin = time.perf_counter()
            clip = causal_clip(frames, steps, step)
            score, feature = scorer(clip, start.instruction, f"{start.tag}:{step}")
            seconds.append(time.perf_counter() - begin)
            scores.append(score)
            features.append(feature)
        if not np.isfinite(scores).all() or not np.isfinite(features).all():
            raise ValueError(f"Nonfinite Robometer output for {start.tag}")
        temporary = target.with_suffix(".npz.part")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, steps=candidates, scores=scores, embeddings=features, seconds=seconds)
        temporary.replace(target)
        peak_mib = torch.cuda.max_memory_allocated() / 2**20
        print(f"{start.tag}: {len(candidates)} Robometer prefixes, {sum(seconds):.1f} s, "
              f"peak allocated {peak_mib:.0f} MiB", flush=True)


def read_scores(output, start):
    with np.load(output / "scores" / f"{start.tag}.npz", allow_pickle=False) as data:
        return data["steps"], data["scores"], data["seconds"]


def select_threshold(score_rows):
    levels = np.unique(np.concatenate([scores for _, scores, _ in score_rows]))
    if len(levels) == 0:
        raise ValueError("Calibration has no scored candidates")
    levels = np.append(levels, np.nextafter(levels[-1], np.inf))

    def optimum_key(level):
        planned = [choose_trigger(steps, scores, level, n) or n for steps, scores, n in score_rows]
        average = float(np.mean([step / row[2] for step, row in zip(planned, score_rows, strict=True)]))
        return abs(average - TARGET_STOP_FRACTION), -float(level), average

    _, neg_threshold, achieved = min(optimum_key(level) for level in levels)
    return -neg_threshold, achieved


def calibrate(output):
    starts = [Start(**row) for row in read_jsonl(output / "split_ids.jsonl")]
    calibration = [start for start in starts if start.split == "calibration"]
    if not calibration or {x.seed for x in calibration} & {s.seed for s in starts if s.split == "development"}:
        raise ValueError("Expected disjoint calibration and development seeds")
    rows = []
    for start in calibration:
        steps, scores, _ = read_scores(output, start)
        rows.append((steps, scores, start.deadline))
    threshold, achieved = select_threshold(rows)
    config = {"study": "logged ten-step delay diagnostic", "threshold": threshold, "hold_steps": HOLD_STEPS,
              "interval_steps": INTERVAL_STEPS, "steps_per_second": STEPS_PER_SECOND,
              "target_mean_deadline_fraction": TARGET_STOP_FRACTION,
              "calibration_mean_deadline_fraction": achieved,
              "calibration_tags": [start.tag for start in calibration], "timing_clock": "simulation steps"}
    path = output / "locked_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("A different calibration was already locked in this directory")
    write_json(path, config)
    print(f"Threshold {threshold:.6g} gives mean calibration stop {achieved:.1%} of the deadline", flush=True)


def object_positions(env, family):
    if family == "CubeHandover":
        objects = [env.cube]
    elif family == "StackTwoBlocks":
        objects = env.blocks
    elif family == "PickSingleBookFromTable":
        objects = [env.books[0]]
    elif family == "LiftPot":
        objects = [env.kitchenpot]
    else:
        objects = []  # Match the collector's empty position list for the remaining tasks.
    return [float(v) for obj in objects for v in obj.body.get_position()]


def legacy_initial_fingerprint(observation, env, family):
    values = object_positions(env, family) + list(np.asarray(observation["proprioception"], np.float64))
    return hashlib.md5(np.asarray(values, np.float64).tobytes()).hexdigest()[:12]


def checkpoint_fingerprint(observation, env, family, action):
    digest = hashlib.sha256()
    for value in (observation["proprioception"], object_positions(env, family), action, np.random.get_state()[1]):
        digest.update(np.asarray(value).tobytes())
    digest.update(str(np.random.get_state()[2:]).encode())
    return digest.hexdigest()


def step_result(env, action):
    obs, _, terminated, truncated, _ = env.step(action)
    success = bool(env.success)
    return obs, success, bool(env.fail or truncated or (terminated and not success))


def replay_branch(env, start, actions, reference, stop, checkpoint, extra_hold=0):
    """Replay logged controls until the branch stop, then use the last issued gripper command."""
    observation, _ = env.reset(seed=start.seed)
    initial = legacy_initial_fingerprint(observation, env, start.family)
    exact = initial == start.initial_fingerprint
    fingerprint = None
    trace = []
    observed_failure = False
    for step, action in enumerate(actions[:stop], 1):
        observation, success, observed_failure = step_result(env, action)
        trace.append(success)
        if step == checkpoint:
            fingerprint = checkpoint_fingerprint(observation, env, start.family, action)
        if observed_failure:
            break
    step_count = len(trace)
    exact &= np.array_equal(trace, reference[:step_count])
    logged_failure = start.termination in FORCED_TERMINATIONS and step_count == len(actions)
    if observed_failure and not logged_failure:
        exact = False
    failure = observed_failure or logged_failure
    data = {"planned_stop": stop, "steps": step_count, "prefix_exact": bool(exact),
            "initial_fingerprint": initial, "checkpoint_fingerprint": fingerprint,
            "forced_failure": failure, "pred_at_stop": bool(trace and trace[-1]),
            "end": None, "all_hold": None, "hold": None, "common_end": None}
    if not exact:
        return data
    if failure:
        data.update(end=False, all_hold=False, common_end=False)
        return data
    if step_count != stop or step_count < 1:
        data["prefix_exact"] = False
        return data
    hold = np.zeros_like(actions[0])
    hold[12:14] = actions[stop - 1][12:14]
    successes, failed = [], False
    for _ in range(HOLD_STEPS + extra_hold):
        _, success, hold_failed = step_result(env, hold)
        failed = failed or hold_failed
        successes.append(bool(success and not failed))
    data.update(end=successes[HOLD_STEPS - 1], all_hold=all(successes[:HOLD_STEPS]),
                hold="".join(str(int(x)) for x in successes[:HOLD_STEPS]), common_end=successes[-1])
    return data


def make_pair(env, start, actions, reference, steps, scores, seconds, threshold):
    trigger = choose_trigger(steps, scores, threshold, start.deadline)
    at = start.deadline if trigger is None else trigger
    wait_until = at if trigger is None else at + INTERVAL_STEPS
    begin = time.perf_counter()
    now = replay_branch(env, start, actions, reference, at, at, wait_until - at)
    wait = now if trigger is None else replay_branch(env, start, actions, reference, wait_until, at)
    same_fork = now["checkpoint_fingerprint"] == wait["checkpoint_fingerprint"]
    valid = now["prefix_exact"] and wait["prefix_exact"] and same_fork
    row = {"tag": start.tag, "family": start.family, "scene": start.seed, "policy": "RoboEval winner pi0.5",
           "trigger": "deadline_fallback" if trigger is None else "robometer_crossing", "t": at,
           "K": wait_until - at, "deadline": start.deadline, "termination": start.termination,
           "pending_plan_available": False, "action_model_available": False,
           "features": f"scores/{start.tag}.npz", "robometer_seconds_through_trigger": float(seconds[steps <= at].sum()),
           "replay_seconds": time.perf_counter() - begin, "checkpoint_exact": same_fork,
           "excluded": not valid, "now": now, "wait": wait}
    return row


def replay_starts(output):
    import replay_lib
    from roboeval_solution.data.tasks import BUDGET_SECONDS

    starts = [Start(**row) for row in read_jsonl(output / "split_ids.jsonl") if row["split"] == "development"]
    config = json.loads((output / "locked_config.json").read_text())
    threshold = config["threshold"]
    get_env = replay_lib.make_envs_factory()
    pair_dir = output / "replays"
    pair_dir.mkdir(exist_ok=True)
    rows = []
    for start in starts:
        path = pair_dir / f"{start.tag}.json"
        if path.is_file():
            rows.append(json.loads(path.read_text()))
            continue
        if round(STEPS_PER_SECOND * BUDGET_SECONDS[start.family]) != start.deadline:
            raise ValueError(f"The active simulator deadline differs for {start.family}")
        with np.load(Path(start.directory) / "trace" / f"{start.tag}.npz", allow_pickle=False) as data:
            actions, reference = data["actions"], data["succ"]
        if actions.ndim != 2 or actions.shape[1] < 14 or len(actions) != len(reference) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid logged actions for {start.tag}")
        steps, scores, seconds = read_scores(output, start)
        env = get_env(start.family)
        row = make_pair(env, start, actions, reference, steps, scores, seconds, threshold)
        if row["K"]:
            row["deadline_outcome"] = replay_branch(env, start, actions, reference, start.deadline, row["t"])
            three_intervals = row["t"] + 3 * row["K"]
            if three_intervals <= start.deadline:
                row["three_interval_outcome"] = replay_branch(env, start, actions, reference, three_intervals, row["t"])
        else:
            row["deadline_outcome"] = row["now"]
        if start.seed == 8000000:
            repeat = make_pair(env, start, actions, reference, steps, scores, seconds, threshold)
            row["repeat_reproduced"] = all(row[key] == repeat[key] for key in ("now", "wait", "excluded"))
        rows.append(row)
        write_json(path, row)
        print(f"{start.tag}: t={row['t']} K={row['K']} now={row['now']['end']} wait={row['wait']['end']} "
              f"exact={not row['excluded']}", flush=True)
    write_jsonl(output / "pairs.jsonl", rows)


def outcome_counts(rows, field="end"):
    return tuple(sum((row["now"][field], row["wait"][field]) == value for row in rows)
                 for value in ((True, True), (True, False), (False, True), (False, False)))


def bootstrap_difference(groups):
    rng = np.random.default_rng(20261214)
    by_task = []
    for group in groups:
        difference = np.array([int(row["wait"]["end"]) - int(row["now"]["end"]) for row in group])
        by_task.append(rng.choice(difference, size=(5000, len(difference)), replace=True).mean(axis=1))
    return np.quantile(np.mean(by_task, axis=0), (0.025, 0.975)).tolist()


def report(output):
    import csv

    rows = read_jsonl(output / "pairs.jsonl")
    valid = [row for row in rows if not row["excluded"]]
    excluded = [row["tag"] for row in rows if row["excluded"]]
    groups = {task: [row for row in valid if row["family"] == task] for task in TASKS}
    if any(not group for group in groups.values()):
        raise ValueError("One or more tasks have no valid pairs")
    fields = ["task", "valid", "triggered", "both", "now_only", "wait_only", "neither", "bound_pp"]
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for task, group in [("all", valid), *groups.items()]:
            both, now_only, wait_only, neither = outcome_counts(group)
            writer.writerow(dict(task=task, valid=len(group), triggered=sum(row["K"] > 0 for row in group),
                                 both=both, now_only=now_only, wait_only=wait_only, neither=neither,
                                 bound_pp=round(100 * min(now_only, wait_only) / len(group), 3)))
    both, now_only, wait_only, neither = outcome_counts(valid)
    now_rate = (both + now_only) / len(valid)
    wait_rate = (both + wait_only) / len(valid)
    within = sum(min(outcome_counts(group)[1:3]) for group in groups.values()) / len(valid)
    ci = bootstrap_difference(groups.values())
    bounds = "\n".join(f"- {task} has {len(group)} valid starts and outcome counts {outcome_counts(group)}."
                       for task, group in groups.items())
    replay_repeat = [row["repeat_reproduced"] for row in rows if "repeat_reproduced" in row]
    diagnostic = {key: [row[key] for row in valid if key in row and row[key]["prefix_exact"]]
                  for key in ("deadline_outcome", "three_interval_outcome")}
    diagnostic_lines = " ".join(f"{key.removesuffix('_outcome').replace('_', ' ').capitalize()}: "
                                f"{sum(branch['end'] for branch in branches)}/{len(branches)} successful holds."
                                for key, branches in diagnostic.items() if branches)
    mean_steps = [float(np.mean([row[key]["steps"] for row in valid])) for key in ("now", "wait")]
    tentative = (
        "Verify genuinely pending actions and expand development data before fitting a selector."
        if within else "Expand development data and inspect trigger coverage before deciding whether to fit a selector."
    )
    config = json.loads((output / "locked_config.json").read_text())
    text = f"""# RoboEval ten-step timing diagnostic

{len(valid)} of {len(rows)} planned development starts reproduced exactly. A frozen completion score with threshold {config['threshold']:.6g} triggered {sum(row['K'] > 0 for row in valid)} valid starts. The calibration mean fell at {config['calibration_mean_deadline_fraction']:.1%} of the deadline. All trigger misses evaluated the same deadline hold in both branches.

An immediate hold succeeded in {now_rate:.1%} of valid starts. Waiting ten logged steps then holding succeeded in {wait_rate:.1%}. The task-macro wait-minus-now interval from scene resampling within task was [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] percentage points.

In order, the outcome counts are both succeed, stop only, wait only, and neither. Overall they were {(both, now_only, wait_only, neither)}. The common-end-time counts were {outcome_counts(valid, 'common_end')}. The perfect selector's gain over the better global constant rule was {100 * min(now_only, wait_only) / len(valid):.2f} points. The gain over the best constant choice within each task was {100 * within:.2f} points.

{bounds}

Replay exclusions ({len(excluded)} of {len(rows)} planned starts) were {', '.join(excluded) or 'none'}. Their maximum direct weight in all-start success is {100 * len(excluded) / len(rows):.2f} points. {sum(replay_repeat)} of {len(replay_repeat)} repeated pairs reproduced both branches. {diagnostic_lines}

Both branches used the benchmark's action deadline and five-second simulator hold, with forced failures retained. The mean action steps were {mean_steps[0]:.1f} for the immediate hold and {mean_steps[1]:.1f} for the delayed hold. The stored delay is a ten-step prefix of recorded actions. Pending-plan inputs are absent. Simulated action steps and measured scorer runtimes are reported independently.

{tentative}
"""
    (output / "pilot.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("split", "score", "calibrate", "replay", "report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.phase == "split":
        if args.runs is None or args.jobs is None:
            parser.error("split requires --runs and --jobs")
        create_split(args.runs, args.jobs, args.output)
    elif args.phase == "score":
        if args.checkpoint is None or not 0 <= args.shard_id < args.shards:
            parser.error("score requires --checkpoint and a valid shard index")
        score_starts(args.output, args.checkpoint, args.shard_id, args.shards)
    elif args.phase == "calibrate":
        calibrate(args.output)
    elif args.phase == "replay":
        replay_starts(args.output)
    else:
        report(args.output)


if __name__ == "__main__":
    main()
