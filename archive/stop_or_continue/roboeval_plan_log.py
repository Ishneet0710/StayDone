"""Log a RoboEval response at its policy boundary, before issuing its controls."""

import argparse
import ast
from pathlib import Path

import numpy as np


class BoundaryLog:
    def __init__(self):
        self.rows = []

    def save(self, path, issued_actions):
        if not self.rows:
            raise ValueError(f"No policy plans were recorded for {path}")
        path = Path(path)
        rows = self.rows
        timeline = np.stack([row["t"] for row in rows])
        intervals = np.stack([row["K"] for row in rows])
        if timeline[0] != 0 or not np.array_equal(timeline[1:], timeline[:-1] + intervals[:-1]):
            raise ValueError(f"Noncontiguous planning boundaries for {path}")
        for row in rows:
            start, count = int(row["t"]), int(row["K"])
            executed = issued_actions[start:start + count]
            if len(executed) == 0 or not np.array_equal(executed, row["pending_actions"][:len(executed)]):
                raise ValueError(f"Recorded plan differs from the issued prefix at step {start} in {path}")
        data = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".npz.part")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **data)
        temporary.replace(path)

    def capture(self, step, observation, response, pending, inpaint, last_action, grip_threshold, request_seconds):
        model = np.asarray(response["actions_model"], dtype=np.float32).copy()
        env = np.asarray(response["actions_env"], dtype=np.float32).copy()
        pending = np.asarray(pending, dtype=np.float32).copy()
        pending[:, 12:14] = (pending[:, 12:14] > grip_threshold).astype(np.float32)
        self.rows.append({
            "t": step,
            "K": len(pending),
            "head": np.asarray(observation["rgb_head"], dtype=np.uint8).copy(),
            "proprioception": np.asarray(observation["proprioception"], dtype=np.float32).copy(),
            "grippers": np.asarray(observation["proprioception_grippers"], dtype=np.float32).copy(),
            "pending_actions": pending,
            "proposed_model_actions": model,
            "proposed_environment_actions": env,
            "queue_present": inpaint is not None,
            "queue_model_actions": np.zeros_like(model) if inpaint is None else np.asarray(inpaint["chunk"], dtype=np.float32).copy(),
            "queue_model_executed": 0 if inpaint is None else inpaint["executed"],
            "queue_model_keep": 0 if inpaint is None else inpaint["keep"],
            "last_command_present": last_action is not None,
            "last_gripper_command": np.zeros(2, dtype=np.float32) if last_action is None else last_action[12:14].copy(),
            "request_seconds": float(request_seconds),
            "server_inference_seconds": float(response["infer_ms"]) / 1000,
        })


def instrument(collector):
    """Instrument the continued-rollout generator's output without changing simulator actions."""
    edits = (
        ("SNAP_EVERY = 10\n", "SNAP_EVERY = 10\n"
         "from roboeval_plan_log import BoundaryLog\n"
         "PLAN_DIR = Path(os.environ['PLAN_DIR']) if os.environ.get('PLAN_DIR') else None\n"),
        ("        self.init_hash = None\n", "        self.init_hash = None\n"
         "        self.boundary_log = BoundaryLog() if PLAN_DIR is not None else None\n"
         "        self.boundary_queue = None\n"),
        ("        self._t_req = time.perf_counter()\n        self.client.send(req)\n",
         "        self.boundary_queue = req['inpaint']\n"
         "        self._t_req = time.perf_counter()\n        self.client.send(req)\n"),
        ("        self.plan_exec = ar.resample_deltas(self.plan_env, self.replan, self.n_exec)  # env actions of this call\n",
         "        self.plan_exec = ar.resample_deltas(self.plan_env, self.replan, self.n_exec)  # env actions of this call\n"
         "        if self.boundary_log is not None:\n"
         "            self.boundary_log.capture(self.t, self.obs, resp, self.plan_exec, self.boundary_queue,\n"
         "                                      self.acts[-1] if self.acts else None, self.grip_thr,\n"
         "                                      time.perf_counter() - self._t_req)\n"),
        ("        if TRACE_DIR is not None:\n            TRACE_DIR.mkdir(parents=True, exist_ok=True)\n",
         "        if self.boundary_log is not None:\n"
         "            self.boundary_log.save(PLAN_DIR / f'{tag}.npz', np.asarray(self.acts))\n"
         "        if TRACE_DIR is not None:\n            TRACE_DIR.mkdir(parents=True, exist_ok=True)\n"),
    )
    for previous, next_text in edits:
        if collector.count(previous) != 1:
            raise ValueError(f"The pinned collector has changed at {previous!r}")
        collector = collector.replace(previous, next_text, 1)
    ast.parse(collector)
    return collector


def verify_smoke(run):
    """Verify pending controls for a fresh run and replay one fixed boundary per scene."""
    import replay_lib
    from roboeval_timing import Start, TASKS, read_jsonl, replay_branch, write_jsonl

    episodes = read_jsonl(run / "episodes.jsonl")
    if not episodes or any("cont" not in row for row in episodes):
        raise ValueError("The instrumented collector did not finish every episode")
    get_env = replay_lib.make_envs_factory()
    evidence = []
    for episode in episodes:
        task = episode["family"]
        deadline, instruction = TASKS[task]
        cont = episode["cont"]
        tag = cont["tag"]
        if cont["norm_steps"] != deadline:
            raise ValueError(f"The normal deadline changed for {tag}")
        start = Start(task, "development", episode["seed"], tag, str(run), deadline,
                      instruction, episode["termination"], cont["init_hash"])
        with np.load(run / "trace" / f"{tag}.npz", allow_pickle=False) as trace:
            actions, reference = trace["actions"], trace["succ"]
        with np.load(run / "plans" / f"{tag}.npz", allow_pickle=False) as plan:
            timeline, intervals = plan["t"], plan["K"]
            pending = plan["pending_actions"]
            limits = np.minimum(intervals, len(actions) - timeline)
            if (timeline[0] != 0 or not np.array_equal(timeline[1:], timeline[:-1] + intervals[:-1])
                    or np.any(limits <= 0) or timeline[-1] + limits[-1] != len(actions)):
                raise ValueError(f"The logged boundary coverage is incomplete for {tag}")
            for step, count, controls in zip(timeline, limits, pending, strict=True):
                np.testing.assert_array_equal(controls[:count], actions[step:step + count])
            eligible = np.flatnonzero((timeline >= deadline / 2) & (timeline + intervals <= deadline))
            summary = {"tag": tag, "scene": start.seed, "task": task, "deadline": deadline,
                       "pending_plan_available": True, "boundaries": len(timeline),
                       "K_values": np.unique(intervals).tolist(), "boundary_rule": "first at or after half deadline",
                       "request_seconds": float(plan["request_seconds"].sum()),
                       "server_seconds": float(plan["server_inference_seconds"].sum())}
            if not len(eligible):
                evidence.append({**summary, "status": "no_eligible_boundary", "termination": start.termination})
                continue
            index = eligible[0]
            step, interval = int(timeline[index]), int(intervals[index])
            executed = int(limits[index])
            wait_actions = actions.copy()
            wait_actions[step:step + executed] = pending[index, :executed]
            env = get_env(task)
            observation, _ = env.reset(seed=start.seed)
            for action in actions[:step]:
                observation, *_ = env.step(action)
            for key in ("proprioception", "proprioception_grippers"):
                plan_key = "grippers" if key == "proprioception_grippers" else key
                np.testing.assert_array_equal(np.asarray(observation[key], dtype=np.float32), plan[plan_key][index])
            now = replay_branch(env, start, actions, reference, step, step, interval)
            wait = replay_branch(env, start, wait_actions, reference, step + interval, step)
            if not (now["prefix_exact"] and wait["prefix_exact"]
                    and now["checkpoint_fingerprint"] == wait["checkpoint_fingerprint"]):
                raise ValueError(f"The two replay branches differ before the fork for {tag}")
            evidence.append({**summary, "status": "verified", "t": step, "K": interval,
                             "branch_request_seconds": float(plan["request_seconds"][index]),
                             "branch_server_seconds": float(plan["server_inference_seconds"][index]),
                             "now": now, "wait": wait})
    write_jsonl(run / "smoke_replay.jsonl", evidence)
    print(f"Verified pending controls in {len(evidence)} episodes; "
          f"{sum(row['status'] == 'verified' for row in evidence)} had matched replay branches.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--verify-smoke", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.verify_smoke:
        verify_smoke(args.verify_smoke)
    elif args.output is None:
        parser.error("--source requires --output")
    else:
        args.output.write_text(instrument(args.source.read_text()))


if __name__ == "__main__":
    main()
