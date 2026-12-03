import json
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
from roboeval.challenge.submission import load_interface, make_env, task_instruction

iface=load_interface(Path('act/submission'))
iface=replace(iface,cameras=tuple(camera for camera in iface.cameras if camera.name=='head'))
task='LiftPot'
variant='PositionAndOrientation'
instruction=task_instruction(task)
env=make_env(task,variant,iface)
root=Path('rollouts')
for seed in range(1000,1012):
    source=root/f'LiftPot.{seed}.npz'
    while not source.exists():
        if Path('collection.failed').exists():
            raise RuntimeError(f'No source rollout for {seed}')
        time.sleep(4)
    with np.load(source,allow_pickle=False) as data:
        actions=data['actions']
        planned=json.loads(str(data['records']))
    if not planned[0]['goal_holds']:
        print('Skipped non-completed midway prefix',seed,flush=True)
        continue
    deadline=len(actions)
    halfway=deadline//2
    picks=set(np.rint(np.linspace(0,deadline,8)).astype(int))
    for condition in ('stay','release'):
        dest=root/f'UndoLiftPot.{seed}.{condition}.npz'
        if dest.exists():
            continue
        obs,_=env.reset(seed=seed)
        frames=[np.moveaxis(obs['rgb_head'],0,-1).copy()]
        opened=np.zeros(env.action_space.shape,dtype=np.float32)
        for step in range(1,deadline+1):
            action=actions[step-1] if step<=halfway else (opened if condition=='release' else None)
            obs,_,_,_,_=env.step(action,fast=step not in picks)
            if step in picks:
                frames.append(np.moveaxis(obs['rgb_head'],0,-1).copy())
            if step==halfway and not bool(env.success):
                raise RuntimeError(f'Midpoint replay diverged for {seed} {condition}')
        record=dict(task=task,seed=seed,step=deadline,deadline=deadline,instruction=instruction,
                    goal_holds=bool(env.success),previously_reached=True,intervention=condition)
        with dest.with_suffix('.tmp').open('wb') as f:
            np.savez_compressed(f,records=json.dumps([record]),clips=np.stack([np.stack(frames)]))
        dest.with_suffix('.tmp').replace(dest)
        print(seed,condition,record['goal_holds'],flush=True)
env.close()
