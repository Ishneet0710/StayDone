"""TOPReward-32B scoring of pi05_fixedH in 2 lanes (run_model.py shards), each on 2 GPUs with >= 40 GB free. Lane 1 waits until the random LoRA row
has taken its GPU. Resumable. Never touches other jobs."""
import subprocess, sys, time
from pathlib import Path
sys.path.insert(0, "/mnt/nas/ishneet/qplan/qplan_code/scripts")
from oracle_rounds import gpu_mem_free, log
procs = []
for lane in range(2):
    if True:
        while "train random on GPU" not in open("/mnt/nas/ishneet/logs/pi05_row_random.log").read(): time.sleep(60)
    prev = None
    while True:
        free = [g for g, mb in sorted(gpu_mem_free().items(), key=lambda x: -x[1]) if mb >= 40000]
        if len(free) >= 2 and prev == free[:2]: break
        prev = free[:2] if len(free) >= 2 else None; time.sleep(60)
    gs = ",".join(map(str, free[:2]))
    cmd = ("source /mnt/nas/ishneet/qplan/reward_panel/env.sh; cd /mnt/nas/ishneet/qplan/reward_panel/code; source /mnt/nas/ishneet/qplan/topreward_env/bin/activate; "
           f"for K in 0 1 2; do RP_BASE=/mnt/nas/ishneet/qplan/data/rollouts/pi05_fixedH/panel/trial$K RP_OUT=/mnt/nas/ishneet/qplan/data/rollouts/pi05_fixedH/reward_scores/trial$K "
           f"CUDA_VISIBLE_DEVICES={gs} python run_model.py topreward_32b {lane} 2 full >> /mnt/nas/ishneet/logs/pi05_score_topreward_lane{lane}.log 2>&1; done")
    procs.append(subprocess.Popen(["bash", "-c", cmd])); log(f"topreward lane {lane} on GPUs {gs}"); time.sleep(300)
for p in procs: p.wait()
log("pi05 topreward scoring done")
