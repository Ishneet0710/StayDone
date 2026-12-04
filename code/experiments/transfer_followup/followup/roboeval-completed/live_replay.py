import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from roboeval.challenge import spec
from roboeval.challenge.submission import EpisodeSpec, load_interface, load_metadata, make_env, task_instruction

bundle=Path('act/submission').resolve()
sys.path.insert(0, str(bundle/'policy'))
from policy import make_policy

interface=load_interface(bundle)
assert interface.control_frequency == 20
policy=make_policy(bundle/'checkpoint', load_metadata(bundle))
variation='PositionAndOrientation'
output=Path('rollouts')
output.mkdir(exist_ok=True)
seeds,tasks=int(sys.argv[1]),sys.argv[2:]
for task in tasks:
    deadline=spec.max_steps(task, 20)
    checkpoints=(deadline//2, 3*deadline//4, deadline)
    frame_steps={s: np.rint(np.linspace(0,s,8)).astype(int) for s in checkpoints}
    capture=set(np.concatenate(list(frame_steps.values())))
    instruction=task_instruction(task)
    env=make_env(task, variation, interface)
    hold_env=make_env(task, variation, replace(interface, cameras=()))
    for seed in range(1000, 1000+seeds):
        dest=output/f'{task}.{seed}.npz'
        if dest.exists():
            continue
        obs,_=env.reset(seed=seed)
        policy.reset(EpisodeSpec(task,variation,task+variation,instruction,seed-1000,seed,seed,20,deadline,env.action_space))
        frames={0: np.moveaxis(obs['rgb_head'],0,-1).copy()}
        executed, successes, truncated_steps=[],[],[]
        for step in range(1,deadline+1):
            action=np.array(policy.act(obs),dtype=np.float32,copy=True)
            obs,_,_,truncated,_=env.step(action)
            if step in capture:
                frames[step]=np.moveaxis(obs['rgb_head'],0,-1).copy()
            executed.append(action)
            successes.append(bool(env.success))
            truncated_steps.append(bool(truncated))
        records,clips=[],[]
        for stop in checkpoints:
            hold_env.reset(seed=seed)
            replay=[]
            for action in executed[:stop]:
                hold_env.step(action, fast=True)
                replay.append(bool(hold_env.success))
            if replay!=successes[:stop]:
                raise RuntimeError(f'replay labels diverged: {task} {seed} {stop}')
            for _ in range(100):
                hold_env.step(None,fast=True)
                after=bool(hold_env.success)
            records.append(dict(task=task,seed=seed,step=stop,deadline=deadline,instruction=instruction,goal_holds=successes[stop-1],previously_reached=any(successes[:stop-1]),after_100_step_hold=after,unhealthy_by_checkpoint=any(truncated_steps[:stop])))
            clips.append(np.stack([frames[i] for i in frame_steps[stop]]))
        with dest.with_suffix('.tmp').open('wb') as f:
            np.savez_compressed(f,records=json.dumps(records),clips=np.stack(clips),actions=np.asarray(executed))
        dest.with_suffix('.tmp').replace(dest)
        print(task,seed,[(r['goal_holds'],r['after_100_step_hold']) for r in records],flush=True)
    env.close()
    hold_env.close()
