import json
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
from roboeval.challenge.submission import load_interface, make_env, task_instruction

task=sys.argv[1]
interface=load_interface(Path('act/submission'))
interface=replace(interface,cameras=tuple(c for c in interface.cameras if c.name=='head'))
env=make_env(task,'PositionAndOrientation',interface)
root=Path('rollouts')
stops=(40,80)
steps={n:np.rint(np.linspace(0,n,8)).astype(int) for n in stops}
frames_to_keep=set(np.concatenate(list(steps.values())))
for seed in range(1000,1012):
    source=root/f'{task}.{seed}.npz'
    dest=root/f'Early{task}.{seed}.npz'
    if dest.exists():
        continue
    while not source.exists():
        if Path('collection.failed').exists():
            raise RuntimeError(f'No source rollout {task} {seed}')
        time.sleep(5)
    with np.load(source,allow_pickle=False) as data:
        actions=data['actions']
    obs,_=env.reset(seed=seed)
    frames={0:np.moveaxis(obs['rgb_head'],0,-1).copy()}
    history=[]
    for step,action in enumerate(actions[:80],start=1):
        obs,_,_,_,_=env.step(action,fast=step not in frames_to_keep)
        history.append(bool(env.success))
        if step in frames_to_keep:
            frames[step]=np.moveaxis(obs['rgb_head'],0,-1).copy()
    records=[dict(task=task,seed=seed,step=n,deadline=len(actions),instruction=task_instruction(task),
                  goal_holds=history[n-1],previously_reached=any(history[:n-1]),fixed_early_time=True) for n in stops]
    clips=np.stack([np.stack([frames[i] for i in steps[n]]) for n in stops])
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,records=json.dumps(records),clips=clips)
    dest.with_suffix('.tmp').replace(dest)
    print(task,seed,[r['goal_holds'] for r in records],flush=True)
env.close()
