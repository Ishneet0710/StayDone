"""Collect a fixed-horizon LIBERO dataset without any NAS dependencies."""
import argparse
import collections
import copy
import json
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from libero.libero import benchmark
from openpi_client import image_tools
from openpi_client.websocket_client_policy import WebsocketClientPolicy

from main import LIBERO_DUMMY_ACTION, _get_libero_env, _quat2axisangle

CALIBRATION = (
    "push_the_plate_to_the_front_of_the_stove",
    "put_the_cream_cheese_in_the_bowl",
    "put_the_wine_bottle_on_the_rack",
    "put_the_wine_bottle_on_top_of_the_cabinet",
)


def task_split():
    suites = benchmark.get_benchmark_dict()
    for name, split in [
        ("libero_spatial", "train"),
        ("libero_object", "train"),
        ("libero_goal", "calibration"),
        ("libero_10", "test"),
    ]:
        suite = suites[name]()
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id)
            if split != "calibration" or Path(task.bddl_file).stem in CALIBRATION:
                yield name, split, suite, task_id, task


def pixels(obs, key):
    img = np.ascontiguousarray(obs[key][::-1, ::-1])
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))


def reset_and_warm(env, initial_state):
    env.seed(7)
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(10):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    return obs


def physics_state(env):
    model, data = env.sim.model._model, env.sim.data._data
    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, signature), dtype=np.float64)
    mujoco.mj_getState(model, data, state, signature)
    return state


def snapshot(env):
    controllers = []
    for robot in env.robots:
        controller = robot.controller
        controller_state = copy.deepcopy({k: v for k, v in vars(controller).items() if k != "sim"})
        controllers.append((controller_state, np.array(robot.gripper.current_action, copy=True)))
    return copy.copy(env.sim.data._data), controllers, (env.env.timestep, env.env.cur_time, env.env.done)


def restore(env, saved):
    saved_data, controllers, clock = saved
    # Copy the full data buffer, including the original contacts and solver state.
    env.sim.data._data = copy.copy(saved_data)
    for robot, (controller, gripper_action) in zip(env.robots, controllers):
        vars(robot.controller).update(copy.deepcopy(controller))
        robot.gripper.current_action = gripper_action.copy()
    env.env.timestep, env.env.cur_time, env.env.done = clock


def hold_at(env, saved, action, success_at_stop, stop):
    restore(env, saved)
    if bool(env.check_success()) != success_at_stop:
        raise RuntimeError(f"Restored state disagreed with policy rollout at step {stop}")
    hold_action = [0.0] * 6 + [action[-1]]
    result = []
    for _ in range(100):
        _, _, success, _ = env.step(hold_action)
        result.append(bool(success))
    return result


def episode(env, initial_state, client, instruction, horizon, measure_holds):
    obs = reset_and_warm(env, initial_state)
    action_plan = collections.deque()
    executed = []

    trace = []
    frames = []
    frame_steps = []
    snapshots = {}
    next_physics = None
    previous = False
    for step in range(1, horizon + 1):
        if not action_plan:
            actions = client.infer({
                "observation/image": pixels(obs, "agentview_image"),
                "observation/wrist_image": pixels(obs, "robot0_eye_in_hand_image"),
                "observation/state": np.concatenate([
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ]),
                "prompt": instruction,
            })["actions"]
            if len(actions) < 5:
                raise RuntimeError("Policy returned fewer than five actions")
            action_plan.extend(actions[:5])
        action = action_plan.popleft().tolist()
        executed.append(action)
        obs, _, success, _ = env.step(action)
        success = bool(success)
        trace.append(success)
        if measure_holds and step in (260, 390, 520):
            snapshots[step] = snapshot(env)
        if measure_holds and step == 391:
            next_physics = physics_state(env)
        if step == 1 or step == horizon or step % 10 == 0 or success != previous:
            image = pixels(obs, "agentview_image")
            ok, jpeg = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            frame_steps.append(step)
            frames.append(jpeg.reshape(-1))
        previous = success
    offsets = np.cumsum([0] + [len(frame) for frame in frames], dtype=np.int32)
    if measure_holds:
        restore(env, snapshots[390])
        _, _, next_success, _ = env.step(executed[390])
        if bool(next_success) != trace[390]:
            raise RuntimeError("Restored state did not reproduce the next rollout label")
        np.testing.assert_allclose(physics_state(env), next_physics, rtol=1e-8, atol=1e-9)
    holds = {
        str(stop): hold_at(env, saved, executed[stop - 1], trace[stop - 1], stop)
        for stop, saved in snapshots.items()
    }
    return (np.array(trace, dtype=np.uint8), np.array(frame_steps), offsets,
            np.concatenate(frames), holds, np.array(executed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--splits", nargs="+", choices=("train", "calibration", "test"),
                   default=("train", "calibration", "test"),
                   help="Use --splits train to regenerate only paired training examples.")
    p.add_argument("--horizon", type=int, default=520)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--hold", action="store_true")
    p.add_argument("--train-holds", action="store_true",
                   help="Also collect held outcomes on the training tasks; use a new output directory")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if not 0 <= args.worker < args.workers or args.trials < 1 or args.horizon < 1:
        p.error("Invalid worker, trial count, or horizon")
    if args.train_holds and not args.hold:
        p.error("--train-holds requires --hold")
    if args.hold and args.horizon != 520:
        p.error("Hold checkpoints require a horizon of 520")
    if args.preflight and not args.hold:
        p.error("Preflight requires hold checks")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = list(task_split())
    if collections.Counter(t[1] for t in tasks) != {"train": 20, "calibration": 4, "test": 10}:
        raise RuntimeError("LIBERO benchmark does not match the registered split")
    client = WebsocketClientPolicy("127.0.0.1", args.port)
    completed = 0
    tasks.sort(key=lambda item: {"test": 0, "calibration": 1, "train": 2}[item[1]])
    tasks = [item for item in tasks if item[1] in args.splits]
    if args.preflight:
        if "test" in args.splits:
            tasks = [item for item in tasks if item[1] == "test" and item[3] in (3, 5, 8)]
        else:
            tasks = tasks[:3]
        if any(item[1] == "train" for item in tasks) and not args.train_holds:
            p.error("training preflight requires --train-holds")
    for i, (suite_name, split, suite, task_id, task) in enumerate(tasks):
        if i % args.workers != args.worker:
            continue
        states = suite.get_task_init_states(task_id)
        env, instruction = _get_libero_env(task, 256, 7)
        try:
            for attempt in range(min(args.trials, len(states))):
                path = args.output / f"{suite_name}_{task_id:02d}_{attempt:03d}.npz"
                measure_holds = args.hold and (split != "train" or args.train_holds)
                if path.exists():
                    if args.train_holds and split == "train":
                        with np.load(path, allow_pickle=False) as existing:
                            if existing["hold_steps"].tolist() != [260, 390, 520]:
                                raise RuntimeError(f"{path} lacks training holds; use a new output directory")
                    completed += 1
                    continue
                started = time.monotonic()
                trace, frame_steps, jpeg_offsets, jpeg, holds, actions = episode(
                    env, states[attempt], client, instruction, args.horizon, measure_holds
                )
                meta = {
                    "suite": suite_name, "split": split, "task_id": task_id,
                    "instruction": instruction, "attempt": attempt,
                    "seconds": round(time.monotonic() - started, 2),
                    "reached": bool(trace.any()), "holds": bool(trace[-1]),
                    "hold_success": {step: values[-1] for step, values in holds.items()},
                    "hold_protocol": "live_simulator_snapshot_v1" if holds else None,
                }
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(
                        f, metadata=json.dumps(meta), trace=trace, frame_steps=frame_steps,
                        jpeg_offsets=jpeg_offsets, jpeg=jpeg, actions=actions,
                        hold_steps=np.array([int(step) for step in holds], dtype=np.int16),
                        hold_traces=np.array(list(holds.values()), dtype=np.uint8).reshape(-1, 100),
                    )
                tmp.replace(path)
                completed += 1
                print(json.dumps(meta), flush=True)
        finally:
            env.close()
    print(f"Worker {args.worker}: {completed} attempts on disk", flush=True)


if __name__ == "__main__":
    main()
