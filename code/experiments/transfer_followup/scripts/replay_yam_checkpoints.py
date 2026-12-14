"""Label fixed YAM stopping checkpoints from saved continued rollouts."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from yam_hold_pilot import CONTROL_HZ, INSTRUCTION, TASK, replay_hold


def replay_episode(env, trajectory, output):
    row = json.loads(trajectory.with_suffix(".json").read_text())
    horizon = row["horizon"]
    hold_steps = len(row["continue_trace"])
    with np.load(trajectory, allow_pickle=False) as data:
        steps = data["frame_steps"]
        visuals = data["top_cam"]
        initial, actions, states = data["initial_state"], data["actions"], data["states"]
        anchors = np.arange(1, 11) * horizon // 10
        indices = np.unique(np.searchsorted(steps, anchors, side="right") - 1)
        records, clips = [], []
        stops = sorted(set(int(steps[index]) for index in indices if index >= 0) | {horizon})
        for stop in stops:
            if stop < 1:
                continue
            replay = replay_hold(env, row["seed"], initial, actions, states, stop, hold_steps)
            n_frames = int(np.searchsorted(steps, stop, side="right"))
            if n_frames == 0:
                raise RuntimeError(f"No causal images available at step {stop} of {trajectory}")
            frames = np.rint(np.linspace(0, n_frames - 1, 8)).astype(int)
            records.append({
                "split": "target", "task_id": TASK, "instruction": INSTRUCTION,
                "seed": row["seed"], "step": stop, "last_frame_step": int(steps[frames[-1]]),
                "control_hz": CONTROL_HZ, "horizon": horizon, "goal_now": row["released_success"][stop - 1],
                "goal_after_hold": replay["hold_trace"][-1] if replay["replay_valid"] else None,
                **replay,
            })
            clips.append(visuals[frames])
    target = output / trajectory.name
    temporary = target.with_suffix(".npz.part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, records=json.dumps(records), clips=np.stack(clips))
    temporary.replace(target)
    n_valid = sum(record["replay_valid"] for record in records)
    print(f"{trajectory.stem}: {n_valid}/{len(records)} verified fixed stops", flush=True)


def replay_first_loss(env, trajectory):
    row = json.loads(trajectory.with_suffix(".json").read_text())
    trace = np.asarray(row["released_success"], dtype=bool)
    changes = np.flatnonzero(trace[:-1] & ~trace[1:]) + 1
    hold_steps = len(row["continue_trace"])
    valid_stops = changes[changes + hold_steps <= len(trace)]
    if not len(valid_stops):
        return None
    stop = int(valid_stops[0])
    with np.load(trajectory, allow_pickle=False) as data:
        replay = replay_hold(
            env, row["seed"], data["initial_state"], data["actions"], data["states"], stop, hold_steps,
        )
    return {
        "seed": row["seed"], "stop_step": stop, "control_hz": CONTROL_HZ,
        "continue_trace": trace[stop:stop + hold_steps].tolist(), **replay,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events", action="store_true", help="Replay just before each trajectory's first loss")
    args = parser.parse_args()
    trials = sorted(args.input.glob("episode_*.npz"))
    if not trials:
        raise RuntimeError(f"No saved YAM rollouts in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    first_row = json.loads(trials[0].with_suffix(".json").read_text())
    env = gym.make(
        TASK, obs_mode="none", control_mode="pd_joint_pos", reward_mode="none",
        render_backend="cpu", render_mode=None,
        max_episode_steps=first_row["horizon"] + len(first_row["continue_trace"]),
        sensor_configs={"shader_pack": "minimal"},
        sim_config={"sim_freq": 150, "control_freq": CONTROL_HZ},
    )
    try:
        if args.events:
            events = [result for trial in trials if (result := replay_first_loss(env, trial)) is not None]
            target = args.output / "undo_events.json"
            target.write_text(json.dumps(events, indent=2) + "\n")
            print(f"Verified {sum(row['replay_valid'] for row in events)}/{len(events)} undo-event forks")
        else:
            for trial in trials:
                if not (args.output / trial.name).exists():
                    replay_episode(env, trial, args.output)
    finally:
        env.close()


if __name__ == "__main__":
    main()
