"""Control for collect_arm_or_scene.py: is it the finish pose that stops a policy, or any unusual arm pose?

Uses the unfinished scenes and finish poses that collect_arm_or_scene.py saved. The arm is moved to a pose, gripper open,
and the policy runs for one full time limit:
  end          where the arm finished this task
  end_lift     12 cm above it
  mirror       the finish pose mirrored left to right about the first pose: as far away and as low, but on the other side
  mirror_lift  12 cm above that
  half         halfway between the first pose and end_lift
Rerun the same command to resume.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "choose_option"))
from collect_options import LIMITS, Runner  # noqa: E402  (also sets the rendering device)

import numpy as np  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from openpi_client.websocket_client_policy import WebsocketClientPolicy  # noqa: E402

import collect  # noqa: E402
from collect_already_done import Fresh, objects  # noqa: E402
from collect_arm_or_scene import UP, go  # noqa: E402
from collect_causes import Log, restore, save  # noqa: E402
from main import _get_libero_env  # noqa: E402


def episode(env, client, instruction, init, limit, finish):
    obs = collect.reset_and_warm(env, init)
    r = Runner(env, Fresh(client), instruction, obs)
    pos, quat = r.pose()
    start = save(env, r)[0]
    end, end_quat = finish[:3], finish[3:]
    mirror = np.array([end[0], 2 * pos[1] - end[1], end[2]])
    meta, arrays = dict(options=[], pose_error={}, moved_by_script={}, mirror_gap=float(np.linalg.norm(mirror - end)),
                        distance=float(np.linalg.norm(end - pos))), {}
    places = dict(end=[end + UP, end], end_lift=[end + UP], mirror=[mirror + UP, mirror], mirror_lift=[mirror + UP],
                  half=[(pos + end + UP) / 2])
    for name, route in places.items():
        restore(env, start)
        s = Runner(env, Fresh(client), instruction, env.env._get_observations(force_update=True))
        before = objects(env)
        for place in [pos + UP / 2, *route]:
            go(s, place, end_quat)
        s.hold(10)
        meta["pose_error"][name] = float(np.linalg.norm(s.pose()[0] - route[-1]))
        meta["moved_by_script"][name] = float(np.linalg.norm(objects(env) - before, axis=1).max())
        env.env.timestep = 0
        log = Log(s, env)
        for _ in range(limit):
            s.policy_step()
            log.add()
        arrays.update(log.arrays(name))
        meta["options"].append(name)
    return meta, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=tuple(LIMITS), required=True)
    p.add_argument("--poses", type=Path, required=True, help="Folder written by collect_arm_or_scene.py for this suite")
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
                name = f"{args.suite}_{task_id:02d}_{trial:03d}.npz"
                path = args.output / name
                if path.exists():
                    continue
                with np.load(args.poses / name, allow_pickle=False) as d:
                    if "finish_pose" not in d:
                        continue
                    finish, parts = d["finish_pose"], json.loads(str(d["metadata"]))
                started = time.monotonic()
                meta, arrays = episode(env, client, instruction, states[trial], limit, finish)
                meta.update({k: parts[k] for k in ("names", "movable", "in_goal", "to_move")})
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
