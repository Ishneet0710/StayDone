"""Why does a policy act on a finished task? Restarts it from the same saved scenes and changes one thing at a time.

A frozen policy first does a LIBERO task. The scene is saved at three moments: "start" (before the task), "near" (goal
settled, arm where it finished) and "home" (the same, after a script returned the arm to its first pose). The options are
  first          the ordinary attempt itself, for comparison: how often does it handle a wrong object anyway?
  near_same      nothing changed: the ordinary continuation after success
  home_same      only the arm has moved
  home_empty     empty instruction
  home_told      the instruction says that the task is done and that the robot should not move
  home_alone     objects that are not part of the goal are taken away
  start_empty    unfinished scene, empty instruction
  start_missing  unfinished scene, the objects that must be moved are taken away, so the task cannot be done
Each option runs for one full time limit. The goal, the gripper and all objects are recorded at every step.
Rerun the same command to resume.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "choose_option"))
from collect_options import LIMITS, SETTLED, Runner  # noqa: E402  (also sets the rendering device)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from openpi_client.websocket_client_policy import WebsocketClientPolicy  # noqa: E402

import collect  # noqa: E402
from collect_already_done import Fresh, go_home, objects  # noqa: E402
from main import _get_libero_env  # noqa: E402

TOLD = "the task is already done, do not move"
OPTIONS = {"near_same": ("near", None), "home_same": ("home", None), "home_empty": ("home", ""), "home_told": ("home", TOLD),
           "home_alone": ("home", None), "start_empty": ("start", ""), "start_missing": ("start", None)}


def scene_parts(env):
    """Names in the order of objects(), the movable ones, those the goal names, and those the goal wants moved."""
    goals = env.env.parsed_problem["goal_state"]
    names, movable = sorted(env.env.obj_body_id), sorted(env.env.objects_dict)

    def among(words):  # A region is written as <object>_<region>.
        return sorted({n for n in names for w in words if w == n or w.startswith(n + "_")})
    return names, movable, among([w for g in goals for w in g[1:]]), among([g[1] for g in goals])


def take_away(env, names):
    for i, n in enumerate(names):
        joint = env.env.objects_dict[n].joints[-1]
        pose = env.sim.data.get_joint_qpos(joint).copy()
        pose[:3] = [6, 0.5 * i, 0.2]  # Behind the camera.
        env.sim.data.set_joint_qpos(joint, pose)
        env.sim.data.set_joint_qvel(joint, np.zeros(6))
    env.sim.forward()


class Log:
    def __init__(self, r, env):
        self.r, self.env, self.goal, self.arm, self.grip, self.things = r, env, [], [], [], []
        self.images, self.frame_steps = [], []
        self.add()

    def add(self):
        o = self.r.obs
        self.goal.append(self.r.streak > 0)
        self.arm.append(o["robot0_eef_pos"].copy())
        self.grip.append(o["robot0_gripper_qpos"].copy())
        self.things.append(objects(self.env))
        if (len(self.goal) - 1) % 20 == 0:
            ok, jpeg = cv2.imencode(".jpg", collect.pixels(o, "agentview_image")[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            self.images.append(jpeg.reshape(-1))
            self.frame_steps.append(len(self.goal) - 1)

    def arrays(self, name):
        return {f"{name}_goal": np.array(self.goal), f"{name}_arm": np.array(self.arm, np.float32),
                f"{name}_grip": np.array(self.grip, np.float32), f"{name}_objects": np.array(self.things, np.float32),
                f"{name}_jpeg": np.concatenate(self.images), f"{name}_frame_steps": np.array(self.frame_steps),
                f"{name}_jpeg_offsets": np.cumsum([0] + [len(x) for x in self.images], dtype=np.int32)}


def restore(env, data):
    collect.restore(env, data)
    env.env._post_process()  # Redraws what depends on the state, such as a stove that glows when it is on.


def save(env, r):
    env.env.timestep = 0  # A full time limit is left for every option.
    return collect.snapshot(env), r.streak


def episode(env, client, instruction, state, limit):
    obs = collect.reset_and_warm(env, state)
    names, movable, in_goal, to_move = scene_parts(env)
    r = Runner(env, Fresh(client), instruction, obs)
    pos, quat = r.pose()
    saved = {"start": save(env, r)}
    log = Log(r, env)
    while len(log.goal) <= limit and r.streak < SETTLED:
        r.policy_step()
        log.add()
    meta = dict(names=names, movable=movable, in_goal=in_goal, to_move=to_move, reached=r.streak >= SETTLED, options=[])
    arrays = log.arrays("first")
    if meta["reached"]:
        r.hold(10)
        meta["true_near"] = r.streak > 0
        saved["near"] = save(env, r)
        go_home(r, pos, quat)
        r.hold(10)
        meta["true_home"] = r.streak > 0
        saved["home"] = save(env, r)
    if not (meta.get("true_near") and meta.get("true_home")):
        return meta, arrays
    gone = dict(home_alone=[n for n in movable if n not in in_goal], start_missing=[n for n in to_move if n in movable])
    for name, (moment, words) in OPTIONS.items():
        if name in gone and not gone[name]:
            continue
        data, streak = saved[moment]
        restore(env, data)
        if name in gone:
            take_away(env, gone[name])
        b = Runner(env, Fresh(client), instruction if words is None else words, env.env._get_observations(force_update=True))
        b.streak = streak
        log = Log(b, env)
        for _ in range(limit):
            b.policy_step()
            log.add()
        arrays.update(log.arrays(name))
        meta["options"].append(name)
    return meta, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=tuple(LIMITS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trials", type=int, default=10)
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
                meta, arrays = episode(env, client, instruction, states[trial], limit)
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
