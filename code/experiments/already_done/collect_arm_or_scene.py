"""Does the arm or the scene decide whether a policy starts the task? Follows collect_causes.py.

A frozen policy first does a LIBERO task. Finished and unfinished scenes are then combined with the arm in several places:
  done_end     finished scene, arm where it finished, gripper open
  done_lift    finished scene, arm 12 cm above that
  done_half    finished scene, arm halfway to its first pose
  done_home    finished scene, arm at its first pose
  undone_end   unfinished scene, arm where it will finish, gripper open
  undone_home  unfinished scene, arm at its first pose (an ordinary start)
The policy runs from each for one full time limit. Before that, its first prediction is recorded with every mix of the
camera images and the arm reading (state) from the four scenes at the end and home poses, several times each.
Rerun the same command to resume.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "choose_option"))
from collect_options import LIMITS, SETTLED, Runner  # noqa: E402  (also sets the rendering device)

import numpy as np  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from openpi_client.websocket_client_policy import WebsocketClientPolicy  # noqa: E402

import collect  # noqa: E402
from collect_already_done import Fresh, objects  # noqa: E402
from collect_causes import Log, save, scene_parts  # noqa: E402
from main import _get_libero_env, _quat2axisangle  # noqa: E402

UP = np.array([0, 0, 0.12])


def go(r, pos, quat, steps=80):
    for _ in range(steps):
        if np.linalg.norm(r.pose()[0] - pos) < 0.01:
            break
        r.toward(pos, quat, -1.0)


def look(obs):
    """What the policy is given, split into images and arm reading."""
    images = {"observation/image": collect.pixels(obs, "agentview_image"),
              "observation/wrist_image": collect.pixels(obs, "robot0_eye_in_hand_image")}
    state = np.concatenate([obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]])
    return images, state


def episode(env, client, instruction, init, limit, samples):
    obs = collect.reset_and_warm(env, init)
    names, movable, in_goal, to_move = scene_parts(env)
    r = Runner(env, Fresh(client), instruction, obs)
    pos, quat = r.pose()
    saved = {"undone_home": save(env, r)}
    first = Log(r, env)
    while len(first.goal) <= limit and r.streak < SETTLED:
        r.policy_step()
        first.add()
    meta = dict(names=names, movable=movable, in_goal=in_goal, to_move=to_move, reached=r.streak >= SETTLED, options=[], pose_error={})
    arrays = first.arrays("first")
    if not meta["reached"]:
        return meta, arrays
    end, end_quat = r.pose()
    arrays["finish_pose"] = np.r_[end, end_quat]
    for _ in range(5):
        r.toward(end, end_quat, -1.0)
    r.hold(10)
    if r.streak:
        saved["done_end"] = save(env, r)
    for name, place in (("done_lift", end + UP), ("done_half", (end + UP + pos) / 2), ("done_home", pos)):
        go(r, place, quat if name == "done_home" else end_quat)
        r.hold(10)
        meta["pose_error"][name] = float(np.linalg.norm(r.pose()[0] - place))
        if r.streak:
            saved[name] = save(env, r)
    if not {"done_end", "done_home"} <= saved.keys():
        return meta, arrays

    collect.restore(env, saved["undone_home"][0])
    r = Runner(env, Fresh(client), instruction, env.env._get_observations(force_update=True))
    before = objects(env)
    for place in (pos + UP / 2, end + UP, end):
        go(r, place, end_quat)
    r.hold(10)
    meta["pose_error"]["undone_end"] = float(np.linalg.norm(r.pose()[0] - end))
    meta["moved_by_script"] = float(np.linalg.norm(objects(env) - before, axis=1).max())
    if not r.streak:
        saved["undone_end"] = save(env, r)

    looks = {}
    for name, (data, streak) in saved.items():
        collect.restore(env, data)
        b = Runner(env, Fresh(client), instruction, env.env._get_observations(force_update=True))
        b.streak = streak
        if not name.endswith(("lift", "half")):
            looks[name] = look(b.obs)
        log = Log(b, env)
        for _ in range(limit):
            b.policy_step()
            log.add()
        arrays.update(log.arrays(name))
        meta["options"].append(name)
    for a, (images, _) in looks.items():
        for s, (_, state) in looks.items():
            seen = {**images, "observation/state": state, "prompt": instruction, "probe": True}
            out = [client.infer(seen)["actions"] for _ in range(samples)]
            arrays[f"probe/{a}/{s}"] = np.asarray(out, np.float32)[:, :10]
    return meta, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=tuple(LIMITS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--samples", type=int, default=5)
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
                meta, arrays = episode(env, client, instruction, states[trial], limit, args.samples)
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
