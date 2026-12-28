"""Look before you start: try, step back, look, and try again only if work is left. Compared at the same total time.

Every method gets twice the time limit of the task, counting every step, scripted ones too. An attempt lasts at most one
limit. "Step back" opens the gripper, lifts the arm and returns it to its first pose.
  once        one long run of the policy, never stopped
  stop        one attempt of --attempt limits, then hold still
  retry       attempts of --attempt limits with a step back after each, until the time is used, without looking
  look        the same, but after each step back the check compares the scene with the picture from before the robot
              started (serve_work_left.py). Finished: hold still for the rest. Not finished: try again
  perfect     as look, with the simulator's goal instead of the check. For reference only
Attempts end on the clock, never on the simulator's goal. All methods continue from one shared first attempt.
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
from collect_already_done import Fresh  # noqa: E402
from collect_causes import Log, restore, save, scene_parts  # noqa: E402
from collect_checked import GROUPS, jpeg  # noqa: E402
from main import _get_libero_env  # noqa: E402

UP = np.array([0, 0, 0.12])


class Rollout:
    """The policy and the scripted moves, one recorded step at a time, until the time is used."""

    def __init__(self, env, client, instruction, moment, total, so_far=None):
        restore(env, moment[0])
        self.env, self.client, self.total = env, client, total
        self.r = Runner(env, Fresh(client), instruction, env.env._get_observations(force_update=True))
        self.r.streak = moment[1]
        self.log = Log(self.r, env)
        if so_far is not None:
            for k in ("goal", "arm", "grip", "things", "images", "frame_steps"):
                setattr(self.log, k, list(getattr(so_far, k)))

    def left(self):
        return self.total - (len(self.log.goal) - 1)

    def policy(self, steps):
        self.r.plan.clear()
        self.r.client = Fresh(self.client)
        for _ in range(min(steps, self.left())):
            self.r.policy_step()
            self.log.add()

    def hold(self, steps):
        for _ in range(min(steps, self.left())):
            self.r.hold(1)
            self.log.add()

    def step_back(self, pos, quat):
        now, q = self.r.pose()
        for target, turn, most in ((now, q, 5), (now + UP, q, 10), (pos, quat, 80)):
            for _ in range(most):
                if not self.left() or (most == 80 and np.linalg.norm(self.r.pose()[0] - pos) < 0.01):
                    break
                self.r.toward(target, turn, -1.0)
                self.log.add()
        self.hold(10)


def episode(env, client, checker, instruction, group, init, limit, attempt):
    obs = collect.reset_and_warm(env, init)
    names, movable, in_goal, to_move = scene_parts(env)
    r = Runner(env, Fresh(client), instruction, obs)
    pos, quat = r.pose()
    before, start = jpeg(obs), save(env, r)
    meta = dict(names=names, movable=movable, in_goal=in_goal, to_move=to_move, looks={}, attempts={})
    arrays, first = {}, int(attempt * limit)
    shared = Rollout(env, client, instruction, start, 2 * limit)
    shared.policy(first)
    parted = save(env, shared.r)
    for name in ("once", "stop", "retry", "look", "perfect"):
        run = Rollout(env, client, instruction, parted, 2 * limit, shared.log)
        looks, attempts = [], 1
        if name == "once":
            run.policy(run.left())
        else:
            while name != "stop" and run.left():
                run.step_back(pos, quat)
                if not run.left():
                    break
                if name in ("look", "perfect"):
                    goal = run.r.streak > 0
                    score = checker.infer(dict(before=before, now=jpeg(run.r.obs), instruction=instruction, group=group))["score"]
                    looks.append([score, goal])
                    if (score > 0) if name == "look" else goal:
                        break
                run.policy(first)
                attempts += 1
            run.hold(run.left())
        arrays.update(run.log.arrays(name))
        meta["looks"][name], meta["attempts"][name] = looks, attempts
    return meta, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=tuple(LIMITS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--attempt", type=float, default=0.8, help="Length of an attempt as a share of the time limit")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--first-trial", type=int, default=20, help="0 to 9 gave training pictures, 10 to 19 led to this method")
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
                meta, arrays = episode(env, client, checker, instruction, GROUPS[task], states[trial], limit, args.attempt)
                meta.update(task=task, trial=trial, instruction=instruction, limit=limit, attempt=args.attempt,
                            seconds=round(time.monotonic() - started, 1))
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, metadata=json.dumps(meta), **arrays)
                tmp.replace(path)
                print(json.dumps({k: meta[k] for k in ("task", "trial", "looks", "attempts", "seconds")}), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
