"""Collect LIBERO rollouts with a 100-step hold every 40 steps, from early motion to well past the time limit.

Reuses the reset, snapshot, restore and hold code of collect.py. Saves both cameras every 10 steps. LIBERO-Goal's four
registered calibration tasks keep that split. All other tasks are labelled train. LIBERO-10 was inspected in earlier work,
so it is development data here. Rerun the same command to resume.
"""
import argparse
import collections
import json
from pathlib import Path
import time

import run_collect

run_collect.use_mujoco_device_selection()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from openpi_client.websocket_client_policy import WebsocketClientPolicy  # noqa: E402

import collect  # noqa: E402
from main import _get_libero_env, _quat2axisangle  # noqa: E402

HORIZON = 520
STOPS = tuple(range(40, HORIZON + 1, 40))
AUDIT = 280  # restore this stop and check that the next simulator state is reproduced
CAMERAS = {"": "agentview_image", "wrist_": "robot0_eye_in_hand_image"}


def episode(env, initial_state, client, instruction):
    obs = collect.reset_and_warm(env, initial_state)
    plan, executed, trace, snapshots = collections.deque(), [], [], {}
    frames, frame_steps = {name: [] for name in CAMERAS}, []
    for step in range(1, HORIZON + 1):
        if not plan:
            actions = client.infer({
                "observation/image": collect.pixels(obs, "agentview_image"),
                "observation/wrist_image": collect.pixels(obs, "robot0_eye_in_hand_image"),
                "observation/state": np.concatenate([obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                                                     obs["robot0_gripper_qpos"]]),
                "prompt": instruction,
            })["actions"]
            if len(actions) < 5:
                raise RuntimeError("Policy returned fewer than five actions")
            plan.extend(actions[:5])
        executed.append(plan.popleft().tolist())
        obs, _, success, _ = env.step(executed[-1])
        trace.append(bool(success))
        if step in STOPS:
            snapshots[step] = collect.snapshot(env)
        if step == AUDIT + 1:
            audit_state = collect.physics_state(env)
        if step == 1 or step % 10 == 0:
            frame_steps.append(step)
            for name, key in CAMERAS.items():
                ok, jpeg = cv2.imencode(".jpg", collect.pixels(obs, key)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                frames[name].append(jpeg.reshape(-1))
    collect.restore(env, snapshots[AUDIT])
    env.step(executed[AUDIT])
    np.testing.assert_allclose(collect.physics_state(env), audit_state, rtol=1e-8, atol=1e-9)
    holds = [collect.hold_at(env, snapshots[s], executed[s - 1], trace[s - 1], s) for s in STOPS]
    arrays = dict(trace=np.array(trace, dtype=np.uint8), actions=np.array(executed), frame_steps=np.array(frame_steps),
                  hold_steps=np.array(STOPS, dtype=np.int16), hold_traces=np.array(holds, dtype=np.uint8))
    for name, images in frames.items():
        arrays[f"{name}jpeg"] = np.concatenate(images)
        arrays[f"{name}jpeg_offsets"] = np.cumsum([0] + [len(x) for x in images], dtype=np.int32)
    return arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--suite", default="libero_goal", choices=("libero_goal", "libero_spatial", "libero_object", "libero_10"))
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.worker < args.workers or args.trials < 1:
        p.error("Invalid worker or trial count")
    args.output.mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    client = WebsocketClientPolicy("127.0.0.1", args.port)
    for task_id in range(args.worker, suite.n_tasks, args.workers):
        task = suite.get_task(task_id)
        split = "calibration" if Path(task.bddl_file).stem in collect.CALIBRATION else "train"
        states = suite.get_task_init_states(task_id)
        env, instruction = _get_libero_env(task, 256, 7)
        try:
            for attempt in range(min(args.trials, len(states))):
                path = args.output / f"{args.suite}_{task_id:02d}_{attempt:03d}.npz"
                if path.exists():
                    continue
                started = time.monotonic()
                arrays = episode(env, states[attempt], client, instruction)
                meta = dict(suite=args.suite, split=split, task_id=task_id, instruction=instruction, attempt=attempt,
                            seconds=round(time.monotonic() - started, 2), reached=bool(arrays["trace"].any()),
                            hold_protocol="live_simulator_snapshot_v1",
                            hold_success={str(s): bool(h[-1]) for s, h in zip(STOPS, arrays["hold_traces"])})
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, metadata=json.dumps(meta), **arrays)
                tmp.replace(path)
                print(json.dumps(meta), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
