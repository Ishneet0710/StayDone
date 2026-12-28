"""Does the best next move depend on the state? Tries several options from the same saved simulator state.

A frozen policy runs a LIBERO-PRO task. At fixed fractions of the time limit, if the goal has not yet held for ten steps,
the state is saved and each option starts from it:
  continue  the policy carries on. Repeats show how often it succeeds by chance alone.
  stop      hold still for 100 steps.
  back_up   retrace the last 40 steps of arm motion, then the policy carries on.
  home      open the gripper, lift, return to the first arm pose, then the policy carries on.
Every option shares one deadline, and scripted steps count. An option succeeds if the goal holds for ten steps in a row and
is still true after a 50-step hold. Stopping at that moment uses the simulator, so results are a ceiling for any verifier.
Scene resets come from the task file and a seed. No pickled initial states are loaded. Rerun the same command to resume.
"""
import argparse
import collections
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_followup" / "pilot"))
import run_collect  # noqa: E402

run_collect.use_mujoco_device_selection()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from openpi_client.websocket_client_policy import WebsocketClientPolicy  # noqa: E402
from robosuite.utils import transform_utils as T  # noqa: E402

import collect  # noqa: E402
from main import LIBERO_DUMMY_ACTION, _quat2axisangle  # noqa: E402

LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
CHECKS, DEADLINE = (0.4, 0.7, 1.0), 1.5
SETTLED, HOLD, STOP_HOLD, BACK = 10, 50, 100, 40
CAMERAS = {"": "agentview_image", "wrist_": "robot0_eye_in_hand_image"}


class Runner:
    def __init__(self, env, client, instruction, obs):
        self.env, self.client, self.instruction, self.obs = env, client, instruction, obs
        self.plan, self.streak, self.grip = collections.deque(), 0, -1.0

    def step(self, action):
        self.obs, _, success, _ = self.env.step(list(action))
        self.grip = float(action[-1])
        self.streak = self.streak + 1 if success else 0
        return bool(success)

    def policy_step(self):
        if not self.plan:
            o = self.obs
            actions = self.client.infer({
                "observation/image": collect.pixels(o, "agentview_image"),
                "observation/wrist_image": collect.pixels(o, "robot0_eye_in_hand_image"),
                "observation/state": np.concatenate([o["robot0_eef_pos"], _quat2axisangle(o["robot0_eef_quat"].copy()),
                                                     o["robot0_gripper_qpos"]]),
                "prompt": self.instruction})["actions"]
            self.plan.extend(np.asarray(actions[:5]).tolist())
        action = self.plan.popleft()
        self.step(action)
        return action

    def pose(self):
        return self.obs["robot0_eef_pos"].copy(), self.obs["robot0_eef_quat"].copy()

    def toward(self, pos, quat, grip):
        """One controller step toward a gripper pose."""
        now, q = self.pose()
        turn = T.quat2axisangle(T.mat2quat(T.quat2mat(quat) @ T.quat2mat(q).T))
        self.step(np.r_[np.clip((pos - now) / 0.05, -1, 1), np.clip(turn / 0.5, -1, 1), grip])

    def hold(self, steps):
        success = False
        for _ in range(steps):
            success = self.step([0.0] * 6 + [self.grip])
        return success

    def run_policy(self, budget):
        """Policy until the goal has settled, then a hold. Returns success and policy steps used."""
        for used in range(budget + 1):
            if self.streak >= SETTLED:
                return self.hold(HOLD), used
            if used < budget:
                self.policy_step()
        return False, budget


def option(r, name, history, budget):
    if name == "stop":
        return r.hold(STOP_HOLD), 0
    script = 0
    if name == "back_up":
        for pos, quat, grip in history[-BACK - 1:-1][::-1]:
            r.toward(pos, quat, grip)
            script += 1
    elif name == "home":
        pos, quat = r.pose()
        for _ in range(5):
            r.toward(pos, quat, -1.0)
        for _ in range(10):
            r.toward(pos + [0, 0, 0.12], quat, -1.0)
        script = 15
        while script < 60 and np.linalg.norm(r.pose()[0] - history[0][0]) > 0.02:
            r.toward(history[0][0], history[0][1], -1.0)
            script += 1
    success, used = r.run_policy(max(0, budget - script))
    return success, script + used


def episode(env, client, instruction, seed, limit, repeats):
    env.seed(seed)
    np.random.seed(seed)
    obs = env.reset()
    for _ in range(10):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    r = Runner(env, client, instruction, obs)
    deadline, checks = round(DEADLINE * limit), [round(f * limit) for f in CHECKS]
    history, saved, frames, frame_steps = [(*r.pose(), -1.0)], {}, {n: [] for n in CAMERAS}, []
    step = 0
    while step < deadline and r.streak < SETTLED:
        r.policy_step()
        step += 1
        history.append((*r.pose(), r.grip))
        if step == 1 or step % 10 == 0 or step in checks:
            frame_steps.append(step)
            for n, key in CAMERAS.items():
                ok, jpeg = cv2.imencode(".jpg", collect.pixels(r.obs, key)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                frames[n].append(jpeg.reshape(-1))
        if step in checks and r.streak < SETTLED:
            saved[step] = (collect.snapshot(env), collect.pixels(r.obs, "agentview_image"), r.streak, r.grip, list(history))
    trunk = r.hold(HOLD) if r.streak >= SETTLED else False
    results = []
    for at, (snap, image, streak, grip, past) in saved.items():
        for name in ("continue", "stop", "back_up", "home"):
            for repeat in range(1 if name == "stop" else repeats):
                collect.restore(env, snap)
                obs = env.env._get_observations(force_update=True)
                if np.abs(collect.pixels(obs, "agentview_image").astype(int) - image.astype(int)).mean() > 1:
                    raise RuntimeError(f"Restored view differs at step {at}")
                b = Runner(env, client, instruction, obs)
                b.streak, b.grip = streak, grip
                success, used = option(b, name, past, deadline - at)
                results.append(dict(step=at, option=name, repeat=repeat, success=bool(success), steps=used))
    arrays = dict(frame_steps=np.array(frame_steps), positions=np.array([h[0] for h in history]),
                  quaternions=np.array([h[1] for h in history]), grips=np.array([h[2] for h in history]))
    for n, images in frames.items():
        arrays[f"{n}jpeg"] = np.concatenate(images)
        arrays[f"{n}jpeg_offsets"] = np.cumsum([0] + [len(x) for x in images], dtype=np.int32)
    return dict(trunk_success=bool(trunk), trunk_steps=step, results=results), arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True, help="Folder with <suite>_swap/*.bddl")
    p.add_argument("--suite", choices=tuple(LIMITS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted((args.tasks / f"{args.suite}_swap").glob("*.bddl"))
    if len(files) != 10:
        p.error(f"Expected ten tasks, found {len(files)}")
    client = WebsocketClientPolicy("127.0.0.1", args.port)
    for task_id in range(args.worker, 10, args.workers):
        env = OffScreenRenderEnv(bddl_file_name=str(files[task_id]), camera_heights=256, camera_widths=256)
        instruction = env.language_instruction
        try:
            for seed in range(args.seeds):
                path = args.output / f"{args.suite}_swap_{task_id:02d}_{seed:03d}.npz"
                if path.exists():
                    continue
                started = time.monotonic()
                meta, arrays = episode(env, client, instruction, seed, LIMITS[args.suite], args.repeats)
                meta.update(task=f"{args.suite}_swap/{task_id:02d}", instruction=instruction, seed=seed,
                            limit=LIMITS[args.suite], seconds=round(time.monotonic() - started, 1))
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, metadata=json.dumps(meta), **arrays)
                tmp.replace(path)
                print(json.dumps({k: v for k, v in meta.items() if k != "results"}), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
