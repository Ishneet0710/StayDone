"""Does a policy leave finished work alone? Starts it on a task that is already done.

A frozen policy first does a LIBERO task itself. Once the goal has held for ten steps, a script opens the gripper, lifts
the arm and returns it to its first pose. If the goal is still true, the state is saved. The arm now looks as it does at
the start of a new episode, but no work remains. Each option then runs for one full time limit from that state:
  same   the policy, with the same instruction. The right behaviour is to do nothing.
  still  no motion. Shows whether the scene stays as it is without the policy.
The frames "start", "done_near" (arm where it finished) and "done_home" (arm back at its first pose) are kept for a second
question: does a success detector change its answer when only the arm has moved? Rerun the same command to resume.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "choose_option"))
from collect_options import CAMERAS, LIMITS, SETTLED, Runner  # noqa: E402  (also sets the rendering device)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from openpi_client.websocket_client_policy import WebsocketClientPolicy  # noqa: E402

import collect  # noqa: E402
from main import _get_libero_env  # noqa: E402


def objects(env):
    ids = env.env.obj_body_id
    return np.array([env.sim.data.body_xpos[ids[n]] for n in sorted(ids)])


class Fresh:
    """Tells the server that a new rollout starts. Only serve_xvla.py, which keeps unused predictions, looks at it."""

    def __init__(self, client):
        self.client, self.fresh = client, True

    def infer(self, obs):
        fresh, self.fresh = self.fresh, False
        return self.client.infer({**obs, "fresh": fresh})


def go_home(r, pos, quat):
    now, q = r.pose()
    for _ in range(5):
        r.toward(now, q, -1.0)
    for _ in range(10):
        r.toward(now + [0, 0, 0.12], q, -1.0)
    for _ in range(80):
        if np.linalg.norm(r.pose()[0] - pos) < 0.01:
            break
        r.toward(pos, quat, -1.0)
    return float(np.linalg.norm(r.pose()[0] - pos))


class Film:
    def __init__(self):
        self.names, self.images = [], {n: [] for n in CAMERAS}

    def add(self, name, obs):
        self.names.append(name)
        for n, key in CAMERAS.items():
            ok, jpeg = cv2.imencode(".jpg", collect.pixels(obs, key)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            self.images[n].append(jpeg.reshape(-1))

    def arrays(self):
        out = dict(frame_names=np.array(self.names))
        for n, images in self.images.items():
            out[f"{n}jpeg"] = np.concatenate(images)
            out[f"{n}jpeg_offsets"] = np.cumsum([0] + [len(x) for x in images], dtype=np.int32)
        return out


def follow(r, env, steps, act, film=None, name=""):
    """Runs one option. Returns the goal, gripper position and object positions after every step."""
    goal, arm, things = [], [r.pose()[0]], [objects(env)]
    for i in range(1, steps + 1):
        act()
        goal.append(r.streak > 0)
        arm.append(r.pose()[0])
        things.append(objects(env))
        if film and i % 10 == 0:
            film.add(f"{name}_{i}", r.obs)
    return np.array(goal), np.array(arm, np.float32), np.array(things, np.float32)


def episode(env, client, instruction, state, limit, repeats):
    obs = collect.reset_and_warm(env, state)
    r, film, arrays = Runner(env, Fresh(client), instruction, obs), Film(), {}
    pos, quat = r.pose()
    film.add("start", r.obs)
    first_arm, used = [pos], 0
    while used < limit and r.streak < SETTLED:
        r.policy_step()
        used += 1
        first_arm.append(r.pose()[0])
        if used % 10 == 0:
            film.add(f"first_{used}", r.obs)
    meta = dict(reached=r.streak >= SETTLED, first_steps=used)
    arrays["first_arm"] = np.array(first_arm, np.float32)
    if meta["reached"]:
        r.hold(10)
        meta["true_near"] = r.streak > 0
        film.add("done_near", r.obs)
        meta["home_error"] = go_home(r, pos, quat)
        r.hold(10)
        meta["true_home"] = r.streak > 0
        film.add("done_home", r.obs)
    if meta.get("true_home") and meta["true_near"]:
        env.env.timestep = 0  # A full time limit is left for every option.
        saved, streak = collect.snapshot(env), r.streak
        for name, repeat in [("still", 0)] + [("same", i) for i in range(repeats)]:
            collect.restore(env, saved)
            b = Runner(env, Fresh(client), instruction, env.env._get_observations(force_update=True))
            b.streak = streak
            act = b.policy_step if name == "same" else (lambda: b.hold(1))
            goal, arm, things = follow(b, env, limit, act, film if name == "same" and repeat == 0 else None, name)
            arrays.update({f"{name}{repeat}_goal": goal, f"{name}{repeat}_arm": arm, f"{name}{repeat}_objects": things})
    return meta, {**arrays, **film.arrays()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=tuple(LIMITS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    client = WebsocketClientPolicy("127.0.0.1", args.port)
    suite, limit = benchmark.get_benchmark_dict()[args.suite](), LIMITS[args.suite]
    for task_id in range(args.worker, suite.n_tasks, args.workers):
        states = suite.get_task_init_states(task_id)
        env, instruction = _get_libero_env(suite.get_task(task_id), 256, 7)
        try:
            for trial in range(min(args.trials, len(states))):
                path = args.output / f"{args.suite}_{task_id:02d}_{trial:03d}.npz"
                if path.exists():
                    continue
                started = time.monotonic()
                meta, arrays = episode(env, client, instruction, states[trial], limit, args.repeats)
                meta.update(task=f"{args.suite}/{task_id:02d}", trial=trial, instruction=instruction, limit=limit,
                            seconds=round(time.monotonic() - started, 1))
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, metadata=json.dumps(meta), **arrays)
                tmp.replace(path)
                print(json.dumps(meta), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
