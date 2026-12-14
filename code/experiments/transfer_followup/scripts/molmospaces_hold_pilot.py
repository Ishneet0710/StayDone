"""Measure a same-state hold versus continuation on MolmoSpaces placement rollouts."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from molmo_spaces.evaluation.benchmark_schema import PickAndPlaceTaskSpec, load_all_episodes
from molmo_spaces.evaluation.eval_main import run_evaluation
from molmo_spaces.evaluation.json_eval_runner import JsonEvalRunner
from molmo_spaces.tasks.pick_and_place_task import PickAndPlaceTask
from olmo.eval.configure_molmo_spaces import FrankaState8ClampAbsPosConfig


STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def snapshot(task):
    env = task.env
    state = np.empty(mujoco.mj_stateSize(env.current_model, STATE_SPEC))
    mujoco.mj_getState(env.current_model, env.current_data, state, STATE_SPEC)
    controller_targets = {
        name: (controller.target.copy(), controller.stationary)
        for name, controller in env.current_robot.controllers.items()
    }
    return state, controller_targets, deepcopy(task._supported_rel_poses)


def restore(task, checkpoint):
    state, targets, support_history = checkpoint
    env = task.env
    model, data = env.current_model, env.current_data
    mujoco.mj_setState(model, data, state, STATE_SPEC)
    mujoco.mj_forward(model, data)
    # Forward reconstructs derived values. Restore integration inputs again for replay.
    mujoco.mj_setState(model, data, state, STATE_SPEC)
    for name, controller in env.current_robot.controllers.items():
        target, stationary = targets[name]
        if stationary:
            controller.set_to_stationary()
        else:
            controller.set_target(target.copy())
        controller.target = target.copy()
    task._supported_rel_poses = deepcopy(support_history)
    for manager in env.object_managers:
        manager.invalidate_data_cache()
    env.camera_manager.registry.update_all_cameras(env)


def run_branch(task, actions):
    """Run physics and the benchmark predicate without mutating rollout video caches."""
    env = task.env
    robot = env.current_robot
    results = []
    for action in actions:
        robot.update_control(deepcopy(action))
        for _ in range(task._n_ctrl_steps_per_policy):
            robot.compute_control()
            env.step(task._n_sim_steps_per_ctrl)
        # The trunk reads info first, then updates the cached success predicate.
        # In this task both calls update the receptacle support history.
        results.append(bool(task.get_info()[0]["success"]))
        task.judge_success()
    return results


def physical_state(task):
    data = task.env.current_data
    return np.concatenate((data.qpos, data.qvel))


def make_runner(output_dir, hold_steps, stable_checks):
    def collect(episode_seed, task, policy, shutdown_event=None, **_kwargs):
        if not isinstance(task, PickAndPlaceTask) or task.env.n_batch != 1:
            raise ValueError("This pilot expects a single MolmoSpaces pick-and-place task")
        task.config.terminate_upon_success = False
        torch.manual_seed(episode_seed)
        observation, _ = task.reset()
        actions, successes, states = [], [], []
        fallback = None
        stable = None
        consecutive_successes = 0
        fallback_step = max(1, (task._task_horizon - hold_steps) // 2)
        while not task.is_done():
            if shutdown_event is not None and shutdown_event.is_set():
                return False
            action = policy.get_action(observation)
            if action is None or action.get("done", False):
                break
            actions.append(deepcopy(action))
            observation, _, _, _, info = task.step(action)
            successes.append(bool(info[0]["success"]))
            states.append(physical_state(task))
            step = len(actions)
            if step % 150 == 0:
                print(f"Episode {episode_seed}: {step} steps, ever succeeded={any(successes)}", flush=True)
            consecutive_successes = consecutive_successes + 1 if successes[-1] else 0
            if step == fallback_step:
                fallback = (step, snapshot(task))
            if stable is None and consecutive_successes >= stable_checks:
                if step + hold_steps <= task._task_horizon:
                    stable = (step, snapshot(task))

        if not successes:
            raise RuntimeError(f"Policy produced no actions for episode {episode_seed}")
        row = {
            "seed": episode_seed,
            "instruction": task.get_task_description(),
            "steps": len(actions),
            "ever_succeeded": any(successes),
            "success_at_end": successes[-1],
            "success_trace": successes,
            "hold_steps": hold_steps,
            "policy_dt_ms": task.config.policy_dt_ms,
        }
        endpoint = snapshot(task)
        selected = stable if stable and stable[0] + hold_steps <= len(actions) else fallback
        if selected and selected[0] + hold_steps <= len(actions):
            step, checkpoint = selected
            end_step = step + hold_steps
            restore(task, checkpoint)
            continued = run_branch(task, actions[step:end_step])
            state_error = float(np.max(np.abs(physical_state(task) - states[end_step - 1])))
            replay_valid = continued == successes[step:end_step] and state_error <= 1e-6
            restore(task, checkpoint)
            hold_action = deepcopy(actions[step - 1])
            hold_action["arm"] = task.env.current_robot.robot_view.get_move_group("arm").joint_pos.copy()
            held = run_branch(task, [hold_action] * hold_steps)
            row.update(
                stop_step=step,
                selected_stable_success=selected is stable,
                success_at_fork=successes[step - 1],
                continue_trace=continued,
                hold_trace=held,
                replay_valid=replay_valid,
                replay_max_state_error=state_error,
            )
            restore(task, endpoint)
        target = output_dir / f"fork_{episode_seed}.json"
        temporary = target.with_suffix(".part")
        temporary.write_text(json.dumps(row, indent=2) + "\n")
        temporary.replace(target)
        print(f"Saved fork results in {target}", flush=True)
        return successes[-1]

    return collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument("--hold-steps", type=int, default=30)
    parser.add_argument("--stable-checks", type=int, default=10)
    parser.add_argument("--use-filament", action="store_true")
    parser.add_argument("--policy-cameras-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    episodes = load_all_episodes(args.benchmark)[args.episode_offset:args.episode_offset + args.episodes]
    if len(episodes) != args.episodes or not episodes:
        raise ValueError(f"Requested {args.episodes} episodes at offset {args.episode_offset} from {args.benchmark}")
    episode_payloads = [episode.model_dump(mode="json") for episode in episodes]
    for index, payload in enumerate(episode_payloads, start=args.episode_offset):
        payload.setdefault("staydone_episode_id", index)
        task_spec = payload["task"]
        if task_spec.get("succ_pos_threshold") is None:
            # The release stores null for an inherited lift threshold. The pinned
            # evaluator expects its schema default, which placement does not use.
            task_spec["succ_pos_threshold"] = PickAndPlaceTaskSpec.model_fields[
                "succ_pos_threshold"
            ].default
        PickAndPlaceTaskSpec.model_validate(task_spec)
        if args.policy_cameras_only:
            aliases = (
                ("droid_shoulder_light_randomization", "exo_camera_1"),
                ("wrist_camera_zed_mini", "wrist_camera"),
            )
            available = {camera["name"] for camera in payload["cameras"]}
            policy_views = {next(name for name in names if name in available) for names in aliases}
            payload["cameras"] = [camera for camera in payload["cameras"] if camera["name"] in policy_views]
    subset = args.output / "benchmark_subset"
    subset.mkdir(exist_ok=True)
    (subset / "benchmark.json").write_text(
        json.dumps(episode_payloads) + "\n"
    )

    # A single worker runs in this process at the pinned MolmoSpaces revision.
    # The released benchmark omits seeds, so its per-house fallback IDs repeat.
    JsonEvalRunner.get_episode_seed = staticmethod(
        lambda _index, episode, _sampler: episode.staydone_episode_id
    )
    JsonEvalRunner.run_single_rollout = staticmethod(
        make_runner(args.output, args.hold_steps, args.stable_checks)
    )
    result = run_evaluation(
        eval_config_cls=FrankaState8ClampAbsPosConfig,
        benchmark_dir=subset,
        checkpoint_path=str(args.checkpoint),
        task_horizon_steps=args.horizon,
        output_dir=str(args.output / "trunks"),
        num_workers=1,
        use_filament=args.use_filament,
    )
    rows = [json.loads(path.read_text()) for path in args.output.glob("fork_*.json")]
    if len(rows) != len(episodes) or result.total_count != len(episodes):
        raise RuntimeError("Missing fork outputs for one or more evaluation episodes")
    if args.episodes == 1 and not rows[0].get("replay_valid", False):
        raise RuntimeError("The smoke-test continuation did not reproduce the rollout")


if __name__ == "__main__":
    main()
