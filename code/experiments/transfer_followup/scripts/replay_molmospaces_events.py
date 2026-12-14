"""Replay the exact action prefixes immediately before natural MolmoSpaces losses."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import h5py
import numpy as np
from molmo_spaces.evaluation.eval_main import run_evaluation
from molmo_spaces.evaluation.json_eval_runner import JsonEvalRunner
from molmo_spaces.policy.base_policy import BasePolicy
from olmo.eval.configure_molmo_spaces import FrankaState8ClampAbsPosConfig

from molmospaces_hold_pilot import restore, run_branch, snapshot


class ReplayPolicy(BasePolicy):
    target_poses = {"grasp": np.eye(4)}

    def reset(self):
        pass

    def get_action(self, observation):
        raise RuntimeError("The event evaluator uses recorded actions")


def first_loss(trace, hold_steps):
    for step in range(1, len(trace) - hold_steps + 1):
        if trace[step - 1] and not trace[step]:
            return step
    return None


def decode_array_map(encoded):
    return {name: np.asarray(value, dtype=np.float32) for name, value in
            json.loads(bytes(encoded).rstrip(b"\x00")).items()}


def read_recorded_actions(shard, house, stop, hold_steps):
    # This pilot records one episode per house. The saver numbers trajectories
    # within each house archive, independently of the rollout seed.
    recordings = list(shard.glob(f"trunks/**/house_{house}/trajectories*.h5"))
    if not recordings:
        raise FileNotFoundError(f"No saved trajectory for house {house} under {shard}")
    if len(recordings) != 1:
        raise RuntimeError(f"Expected one recording for house {house}, found {recordings}")
    recording = recordings[0]
    count = stop + hold_steps
    with h5py.File(recording, "r") as store:
        trajectory = store["traj_0"]
        encoded = trajectory["actions/commanded_action"][1:count + 1]
        if len(encoded) != count:
            raise RuntimeError(f"Expected {count} actions in {recording}, found {len(encoded)}")
        positions = trajectory["obs/agent/qpos"]
        return [decode_array_map(action) for action in encoded], decode_array_map(positions[stop])["arm"]


def make_event_runner(events, output):
    def replay_event(episode_seed, task, **_kwargs):
        trace, actions, stop, hold_steps, original_arm = events[episode_seed]
        task.config.terminate_upon_success = False
        task.reset()
        prefix = run_branch(task, actions[:stop])
        arm = task.env.current_robot.robot_view.get_move_group("arm").joint_pos.copy()
        arm_error = float(np.max(np.abs(arm - original_arm)))
        checkpoint = snapshot(task)
        continued = run_branch(task, actions[stop:stop + hold_steps])
        expected = trace[stop:stop + hold_steps]
        valid = prefix == trace[:stop] and continued == expected and arm_error <= 1e-5
        row = {
            "seed": episode_seed, "instruction": task.get_task_description(), "stop_step": stop,
            "policy_dt_ms": task.config.policy_dt_ms, "replay_valid": valid,
            "prefix_mismatches": sum(a != b for a, b in zip(prefix, trace[:stop], strict=True)),
            "arm_position_error_at_fork": arm_error,
            "continue_trace": continued, "logged_continue_trace": expected,
        }
        if valid:
            restore(task, checkpoint)
            hold = deepcopy(actions[stop - 1])
            hold["arm"] = arm
            row["hold_trace"] = run_branch(task, [hold] * hold_steps)
        path = output / f"event_{episode_seed}.json"
        path.write_text(json.dumps(row, indent=2) + "\n")
        print(f"Event {episode_seed}: verified={valid}, continue={continued[-1]}, "
              f"hold={row.get('hold_trace', [None])[-1]}", flush=True)
        return bool(row.get("hold_trace", [False])[-1])

    return replay_event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--array-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    events, selected, missing = {}, [], []
    for shard in sorted(args.runs.iterdir()):
        if not shard.name.startswith(f"molmo-hold-{args.array_id}["):
            continue
        episodes = json.loads((shard / "benchmark_subset/benchmark.json").read_text())
        specs = {episode["staydone_episode_id"]: episode for episode in episodes}
        for path in sorted(shard.glob("fork_*.json")):
            row = json.loads(path.read_text())
            trace, hold_steps, seed = row["success_trace"], row["hold_steps"], row["seed"]
            stop = first_loss(trace, hold_steps)
            if stop is None:
                continue
            try:
                actions, original_arm = read_recorded_actions(
                    shard, specs[seed]["house_index"], stop, hold_steps
                )
            except FileNotFoundError:
                missing.append(seed)
                continue
            selected.append(specs[seed])
            events[seed] = (trace, actions, stop, hold_steps, original_arm)
    (args.output / "event_manifest.json").write_text(json.dumps({
        "selected": sorted(events), "missing_action_recordings": missing,
    }, indent=2) + "\n")
    if missing:
        raise RuntimeError(f"Missing action recordings for loss events {missing}")
    if not selected:
        (args.output / "undo_events.json").write_text("[]\n")
        print("No eligible loss events")
        return

    subset = args.output / "benchmark_subset"
    subset.mkdir(exist_ok=True)
    (subset / "benchmark.json").write_text(json.dumps(selected) + "\n")
    JsonEvalRunner.get_episode_seed = staticmethod(
        lambda _index, episode, _sampler: episode.staydone_episode_id
    )
    JsonEvalRunner.run_single_rollout = staticmethod(make_event_runner(events, args.output))
    run_evaluation(
        eval_config_cls=FrankaState8ClampAbsPosConfig,
        benchmark_dir=subset, checkpoint_path=args.checkpoint, task_horizon_steps=600,
        output_dir=str(args.output / "eval"), num_workers=1,
        preloaded_policy=ReplayPolicy(config=None),
    )
    event_files = [args.output / f"event_{seed}.json" for seed in sorted(events)]
    missing_results = [path.name for path in event_files if not path.is_file()]
    if missing_results:
        raise RuntimeError(f"Missing event results: {missing_results}")
    (args.output / "undo_events.json").write_text(
        json.dumps([json.loads(path.read_text()) for path in event_files], indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
