"""Runs a policy with and without a check of whether work is left.

The check compares the picture from before the robot started with the one now, every ten steps (serve_work_left.py).
Finished: the arm holds still. Not finished: the policy runs. The first check decides at once. After that it takes two equal
answers in a row to change, so one wrong answer does nothing. The check never uses the simulator's goal. Runs per scene:
  start_plain, start_checked  an ordinary start, for 1.5 times the time limit
  home_plain, home_checked    the policy finished the task and a script returned the arm to its first pose; one time limit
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
from collect_already_done import Fresh, go_home  # noqa: E402
from collect_causes import Log, save, scene_parts  # noqa: E402
from main import _get_libero_env  # noqa: E402

GROUPS = json.loads((Path(__file__).resolve().parent / "task_groups.json").read_text())
EVERY = 10


def jpeg(obs):
    ok, out = cv2.imencode(".jpg", collect.pixels(obs, "agentview_image")[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return out.tobytes()


def run(env, client, checker, instruction, group, moment, steps, before=None):
    """Runs the policy from a saved moment, with the check if a picture from before is given."""
    data, streak = moment
    collect.restore(env, data)
    r = Runner(env, Fresh(client), instruction, env.env._get_observations(force_update=True))
    r.streak = streak
    log, scores, holding, waiting, finished = Log(r, env), [], [], 0, False
    for t in range(steps):
        if before is not None and t % EVERY == 0:
            score = checker.infer(dict(before=before, now=jpeg(r.obs), instruction=instruction, group=group))["score"]
            scores.append(score)
            waiting = waiting + 1 if (score > 0) != finished else 0
            if waiting and (t == 0 or waiting == 2):
                finished, waiting = not finished, 0
                r.plan.clear()
                r.client = Fresh(client)
        holding.append(finished)
        if finished:
            r.hold(1)
        else:
            r.policy_step()
        log.add()
    return log, np.array(scores, np.float32), np.array(holding)


def episode(env, client, checker, instruction, group, init, limit):
    obs = collect.reset_and_warm(env, init)
    names, movable, in_goal, to_move = scene_parts(env)
    r = Runner(env, Fresh(client), instruction, obs)
    pos, quat = r.pose()
    before, start = jpeg(obs), save(env, r)
    meta = dict(names=names, movable=movable, in_goal=in_goal, to_move=to_move, options=[])
    arrays = {}

    def record(name, moment, steps, check):
        log, scores, holding = run(env, client, checker, instruction, group, moment, steps, before if check else None)
        arrays.update(log.arrays(name))
        arrays.update({f"{name}_scores": scores, f"{name}_holding": holding})
        meta["options"].append(name)

    record("start_plain", start, int(1.5 * limit), False)
    record("start_checked", start, int(1.5 * limit), True)
    collect.restore(env, start[0])
    r = Runner(env, Fresh(client), instruction, env.env._get_observations(force_update=True))
    for _ in range(limit):
        if r.streak >= SETTLED:
            break
        r.policy_step()
    meta["reached"] = r.streak >= SETTLED
    if meta["reached"]:
        r.hold(10)
        go_home(r, pos, quat)
        r.hold(10)
        meta["true_home"] = r.streak > 0
        if meta["true_home"]:
            home = save(env, r)
            record("home_plain", home, limit, False)
            record("home_checked", home, limit, True)
    return meta, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=tuple(LIMITS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--first-trial", type=int, default=10, help="Trials 0 to 9 gave the training pictures")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--check-port", type=int, required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    client = WebsocketClientPolicy("127.0.0.1", args.port)
    checker = WebsocketClientPolicy("127.0.0.1", args.check_port)
    suite, limit = benchmark.get_benchmark_dict()[args.suite](), LIMITS[args.suite]
    for task_id in range(args.worker, suite.n_tasks, args.workers):
        states, task = suite.get_task_init_states(task_id), f"{args.suite}/{task_id:02d}"
        env, instruction = _get_libero_env(suite.get_task(task_id), 256, 7)
        try:
            for trial in range(args.first_trial, args.first_trial + args.trials):
                path = args.output / f"{args.suite}_{task_id:02d}_{trial:03d}.npz"
                if path.exists():
                    continue
                started = time.monotonic()
                meta, arrays = episode(env, client, checker, instruction, GROUPS[task], states[trial], limit)
                meta.update(task=task, trial=trial, instruction=instruction, limit=limit, seconds=round(time.monotonic() - started, 1))
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, metadata=json.dumps(meta), **arrays)
                tmp.replace(path)
                print(json.dumps({k: meta[k] for k in ("task", "trial", "reached", "options", "seconds")}), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
