"""Collect LIBERO rollouts with a 100-step hold every 40 steps, from early motion to well past the time limit.

Reuses the reset, snapshot, restore and hold code of collect.py. Saves both cameras every 10 steps. LIBERO-Goal's four
registered calibration tasks keep that split. All other tasks are labelled train. LIBERO-10 was inspected in earlier work,
so it is development data here. Rerun the same command to resume.

With --switch N, the policy gets another task's instruction once the goal has stayed true for a short random time. This
makes undone goals, which are rare otherwise. Labels still follow the first instruction. These rollouts are for training only.
"""
import argparse
import collections
import itertools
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


def choose_switch(suite, task_id, attempt, variant, count=10):
    """Another task to switch to, and how many steps the goal must stay true first. Fixed by the arguments."""
    # Spatial tasks all share one goal, so their second instruction comes from LIBERO-Goal, which has the same objects.
    target = "libero_goal" if suite == "libero_spatial" else suite
    options = [t for t in range(count) if target != suite or t != task_id]
    rng = np.random.default_rng([task_id, attempt, variant])
    return target, int(options[(attempt + variant * 5) % len(options)]), int(rng.integers(5, 46))


def episode(env, initial_state, client, instruction, switch=None):
    obs = collect.reset_and_warm(env, initial_state)
    plan, executed, trace, snapshots = collections.deque(), [], [], {}
    frames, frame_steps = {name: [] for name in CAMERAS}, []
    prompt, streak, switched_at = instruction, 0, 0
    for step in range(1, HORIZON + 1):
        if not plan:
            actions = client.infer({
                "observation/image": collect.pixels(obs, "agentview_image"),
                "observation/wrist_image": collect.pixels(obs, "robot0_eye_in_hand_image"),
                "observation/state": np.concatenate([obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                                                     obs["robot0_gripper_qpos"]]),
                "prompt": prompt,
            })["actions"]
            if len(actions) < 5:
                raise RuntimeError("Policy returned fewer than five actions")
            plan.extend(actions[:5])
        executed.append(plan.popleft().tolist())
        obs, _, success, _ = env.step(executed[-1])
        trace.append(bool(success))
        streak = streak + 1 if success else 0
        if switch and not switched_at and streak >= switch[1]:
            prompt, switched_at = switch[0], step
            plan.clear()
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
                  hold_steps=np.array(STOPS, dtype=np.int16), hold_traces=np.array(holds, dtype=np.uint8), switched_at=np.array(switched_at))
    for name, images in frames.items():
        arrays[f"{name}jpeg"] = np.concatenate(images)
        arrays[f"{name}jpeg_offsets"] = np.cumsum([0] + [len(x) for x in images], dtype=np.int32)
    return arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--suite", default="libero_goal", choices=("libero_goal", "libero_spatial", "libero_object", "libero_10"))
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--switch", type=int, default=0, help="Number of rollouts per reset that change instruction after success")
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
            for attempt, variant in itertools.product(range(min(args.trials, len(states))), range(max(1, args.switch))):
                suffix = f"_switch{variant}" if args.switch else ""
                path = args.output / f"{args.suite}_{task_id:02d}_{attempt:03d}{suffix}.npz"
                if path.exists():
                    continue
                started, extra, switch = time.monotonic(), {}, None
                if args.switch:
                    name, other, delay = choose_switch(args.suite, task_id, attempt, variant, suite.n_tasks)
                    text = benchmark.get_benchmark_dict()[name]().get_task(other).language
                    extra, switch = dict(switch_task=f"{name}/{other:02d}", switch_instruction=text), (text, delay)
                arrays = episode(env, states[attempt], client, instruction, switch)
                meta = dict(suite=args.suite, split=split, task_id=task_id, instruction=instruction, attempt=attempt,
                            seconds=round(time.monotonic() - started, 2), reached=bool(arrays["trace"].any()),
                            hold_protocol="live_simulator_snapshot_v1", **extra,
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
