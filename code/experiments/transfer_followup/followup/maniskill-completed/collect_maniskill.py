import argparse
import importlib
import json
from pathlib import Path
import traceback

import gymnasium as gym
import mani_skill.envs
import numpy as np
from PIL import Image

TASKS = {
    'PickCube-v1': ('pick_cube', 'cube', 'Pick up the cube and move it to the green goal sphere.'),
    'StackCube-v1': ('stack_cube', 'cubeA', 'Stack the red cube on top of the green cube.'),
    'PushCube-v1': ('push_cube', 'obj', 'Push the cube onto the circular target.'),
    'PullCube-v1': ('pull_cube', 'obj', 'Pull the cube onto the circular target.'),
    'PegInsertionSide-v1': ('peg_insertion_side', 'peg', 'Insert the peg into the hole in the box.'),
}
EARLY, BRANCH, DEADLINE, HOLD = 60, 120, 160, 100
EARLY_FRAMES = np.rint(np.linspace(0, EARLY, 8)).astype(int)
END_FRAMES = np.array([0, 20, 40, 60, 80, 120, 140, 160])

class Actions(gym.Wrapper):
    def reset(self, **kwargs):
        self.actions = []
        return self.env.reset(**kwargs)

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        return self.env.step(action)


def success(env):
    return bool(env.unwrapped.evaluate()['success'].item())


def frame(env):
    rgb = env.render()[0].detach().cpu().numpy().astype(np.uint8)
    assert rgb.ndim == 3 and rgb.shape[-1] == 3, rgb.shape
    return np.asarray(Image.fromarray(rgb).resize((256, 256))).copy()


def advance(env, action, count):
    for _ in range(count):
        env.step(action)


def collect_seed(env, solve, actor_name, task, instruction, seed):
    recorder = Actions(env)
    solve(recorder, seed=seed, debug=False, vis=False)
    actions = recorder.actions
    if not actions:
        raise ValueError('planner did not issue an action')
    env.reset(seed=seed)
    frames = {0: frame(env)}
    sample = set(EARLY_FRAMES) | set(END_FRAMES)
    for step in range(1, DEADLINE + 1):
        env.step(actions[min(step - 1, BRANCH - 1, len(actions) - 1)])
        if step in sample:
            frames[step] = frame(env)
        if step == EARLY:
            early = success(env)
        if step == BRANCH:
            reached = success(env)
    last = actions[min(BRANCH - 1, len(actions) - 1)]
    preserve = success(env)
    advance(env, last, HOLD)
    keep_hold = success(env)
    clips = [np.stack([frames[s] for s in EARLY_FRAMES]), np.stack([frames[s] for s in END_FRAMES])]
    meta = {'task': task, 'seed': seed, 'instruction': instruction, 'planner_actions': len(actions), 'success_before_intervention': reached}
    out = [dict(meta, condition='natural', step=EARLY, success=early),
           dict(meta, condition='preserve', step=DEADLINE, success=preserve, after_hold=keep_hold)]
    if not reached:
        return out, clips
    env.reset(seed=seed)
    for step in range(1, BRANCH + 1):
        env.step(actions[min(step - 1, len(actions) - 1)])
    if not success(env):
        raise RuntimeError('same-seed replay disagrees at the intervention checkpoint')
    actor = getattr(env.unwrapped, actor_name)
    actor_state = actor.get_state().clone()
    actor_state[..., 1] += 0.10 if seed % 2 else -0.10
    actor_state[..., 7:] = 0
    actor.set_state(actor_state)
    for step in range(BRANCH + 1, DEADLINE + 1):
        env.step(last)
        if step in sample:
            frames[step] = frame(env)
    displaced = success(env)
    advance(env, last, HOLD)
    displace_hold = success(env)
    out.append(dict(meta, condition='displace', step=DEADLINE, success=displaced, after_hold=displace_hold))
    clips.append(np.stack([frames[s] for s in END_FRAMES]))
    return out, clips


def main():
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=tuple(TASKS))
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--output', type=Path, default=Path('clips'))
    args = p.parse_args()
    module, actor, instruction = TASKS[args.task]
    solve = importlib.import_module('mani_skill.examples.motionplanning.panda.solutions.' + module).solve
    args.output.mkdir(exist_ok=True, parents=True)
    env = gym.make(args.task, obs_mode='none', control_mode='pd_joint_pos', render_mode='rgb_array', sim_backend='cpu')
    failures = []
    for seed in range(20261, 20261 + args.count):
        destination = args.output / f'{args.task}.{seed}.npz'
        if destination.exists():
            continue
        try:
            records, clips = collect_seed(env, solve, actor, args.task, instruction, seed)
            temporary = destination.with_suffix('.tmp')
            with temporary.open('wb') as f:
                np.savez_compressed(f, records=json.dumps(records), clips=np.stack(clips))
            temporary.replace(destination)
            print(args.task, seed, [(r['condition'], r['success'], r.get('after_hold')) for r in records], flush=True)
        except Exception as exc:
            failures.append((seed, str(exc)))
            traceback.print_exc()
    env.close()
    (args.output / f'{args.task}.failures.json').write_text(json.dumps(failures))
    if len(failures) == args.count:
        raise RuntimeError('no usable seed for ' + args.task)


if __name__ == '__main__':
    main()
