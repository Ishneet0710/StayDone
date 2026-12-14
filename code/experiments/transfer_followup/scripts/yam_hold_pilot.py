"""Collect continued YAM rollouts and branch at a reproducible checkpoint."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from sim_eval import tasks  # noqa: F401 - registers the environment
from sim_eval.inference.client import YAMClient
from sim_eval.inference.common import extract_camera, yam_state_adapter


TASK = "BimanualYAMPutEverythingInBox-v1"
INSTRUCTION = "put everything into the box"
CONTROL_HZ = 30
REPLAY_TOLERANCE = 1e-4


def released_success(base_env, info):
    if not bool(info["success"].item()):
        return False
    return not any(
        bool(base_env.agent.is_grasping(obj, arm=arm).item())
        for obj in base_env.objects
        for arm in ("left", "right")
    )


def reset_without_images(env, seed):
    base = env.unwrapped
    base._obs_mode = "none"
    env.reset(seed=seed)
    return base.get_state().cpu().numpy().copy()


def observe_for_policy(base):
    # The pinned ManiSkill release dispatches get_obs on _obs_mode. Keep its
    # original RGB config and bypass sensor work between policy chunk queries.
    base._obs_mode = "rgb"
    try:
        return base.get_obs()
    finally:
        base._obs_mode = "none"


def collect_trunk(env, client, seed, horizon, hold_steps, stable_steps):
    torch.manual_seed(seed)
    initial = reset_without_images(env, seed)
    client.reset()
    base = env.unwrapped
    actions, states, native, released, in_box, frame_steps = [], [], [], [], [], []
    frames = {key: [] for key in client.schema.camera_keys}
    onset = None
    streak = 0
    for index in range(horizon):
        obs = {}
        if not client._queue:
            obs = observe_for_policy(base)
            frame_steps.append(index)
            for key in frames:
                frames[key].append(extract_camera(obs, key).copy())
        action = client.infer(obs, INSTRUCTION)
        _, _, _, _, info = env.step(action)
        actions.append(action.copy())
        states.append(base.get_state().cpu().numpy().copy())
        native.append(bool(info["success"].item()))
        released.append(released_success(base, info))
        in_box.append(int(info["n_in_box"].item()))
        streak = streak + 1 if released[-1] else 0
        step = index + 1
        if onset is None and streak >= stable_steps and step + hold_steps <= horizon:
            onset = step
        if step % 150 == 0:
            print(f"Seed {seed}: {step}/{horizon} steps, ever released success={any(released)}", flush=True)
    return initial, actions, states, native, released, in_box, frame_steps, frames, onset


def replay_hold(env, seed, initial, actions, states, stop, hold_steps):
    replay_initial = reset_without_images(env, seed)
    initial_error = float(np.max(np.abs(initial - replay_initial)))
    if initial_error > REPLAY_TOLERANCE:
        return {"replay_initial_error": initial_error, "replay_valid": False}
    for action in actions[:stop]:
        env.step(action)
    base = env.unwrapped
    state_error = float(np.max(np.abs(states[stop - 1] - base.get_state().cpu().numpy())))
    result = {"replay_initial_error": initial_error, "replay_stop_error": state_error,
              "replay_valid": state_error <= REPLAY_TOLERANCE}
    if not result["replay_valid"]:
        return result

    qpos = base.agent.robot.get_qpos()[0].cpu().numpy()
    hold = yam_state_adapter(qpos)
    # Keep the last issued gripper targets in ManiSkill's normalized action space.
    hold[[6, 13]] = actions[stop - 1][[6, 13]]
    trace = []
    for _ in range(hold_steps):
        _, _, _, _, info = env.step(hold)
        trace.append(released_success(base, info))
    result["hold_trace"] = trace
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=900)
    parser.add_argument("--hold-steps", type=int, default=90)
    args = parser.parse_args()
    if args.episodes < 1 or not 1 <= args.hold_steps < args.horizon:
        parser.error("Use at least one episode and a positive hold shorter than the horizon")
    args.output.mkdir(parents=True, exist_ok=True)

    env = gym.make(
        TASK, obs_mode="rgb", control_mode="pd_joint_pos", reward_mode="none",
        render_backend="cpu", render_mode=None, max_episode_steps=args.horizon,
        sensor_configs={"shader_pack": "minimal"},
        sim_config={"sim_freq": 150, "control_freq": CONTROL_HZ},
    )
    client = YAMClient(url=args.url)
    try:
        for seed in range(args.seed, args.seed + args.episodes):
            initial, actions, states, native, released, in_box, frame_steps, frames, onset = collect_trunk(
                env, client, seed, args.horizon, args.hold_steps, stable_steps=10,
            )
            stop = onset if onset is not None else (args.horizon - args.hold_steps + 1) // 2
            row = {
                "seed": seed, "control_hz": CONTROL_HZ, "horizon": args.horizon,
                "native_success": native, "released_success": released,
                "objects_in_box": in_box,
                "selected_stable_success": onset is not None, "stop_step": stop,
                "continue_trace": released[stop:stop + args.hold_steps],
            }
            row.update(replay_hold(env, seed, initial, actions, states, stop, args.hold_steps))
            with (args.output / f"episode_{seed}.npz.part").open("wb") as temporary:
                np.savez_compressed(
                    temporary, actions=actions, initial_state=initial, states=states,
                    frame_steps=frame_steps, **frames,
                )
            (args.output / f"episode_{seed}.npz.part").replace(args.output / f"episode_{seed}.npz")
            json_path = args.output / f"episode_{seed}.json"
            json_part = json_path.with_suffix(".json.part")
            json_part.write_text(json.dumps(row) + "\n")
            json_part.replace(json_path)
            print(f"Saved seed {seed} to {json_path}; replay valid={row['replay_valid']}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
