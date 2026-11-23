"""TOPReward-32B scoring of the fresh rollouts in NL lanes (run_model.py shards), each on 2 GPUs with >= 40 GB free
(never GPUs 6/7), started once the rollout driver has exited. Resumable (the panel skips scored jobs)."""
import os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_rounds import gpu_mem_free, log  # noqa: E402

DRV, NL = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2
RESERVED = {6, 7}
while Path(f"/proc/{DRV}").exists():
    time.sleep(60)
time.sleep(120)   # let filters_loop write the final index
procs = []
for lane in range(NL):
    while True:
        free = [g for g, mb in sorted(gpu_mem_free().items(), key=lambda x: -x[1]) if mb >= 40000 and g not in RESERVED]
        if len(free) >= 2:
            break
        time.sleep(120)
    gs = ",".join(map(str, free[:2]))
    cmd = ("source /mnt/nas/ishneet/qplan/reward_panel/env.sh; cd /mnt/nas/ishneet/qplan/reward_panel/code; "
           "source /mnt/nas/ishneet/qplan/topreward_env/bin/activate; "
           f"for K in 0 1 2; do RP_BASE=/mnt/nas/ishneet/qplan/data/rollouts/fresh_fixedH/panel/trial$K "
           f"RP_OUT=/mnt/nas/ishneet/qplan/data/rollouts/fresh_fixedH/reward_scores/trial$K CUDA_VISIBLE_DEVICES={gs} "
           f"python run_model.py topreward_32b {lane} {NL} full >> /mnt/nas/ishneet/logs/aoft_score_topreward_32b_lane{lane}.log 2>&1; done")
    procs.append(subprocess.Popen(["bash", "-c", cmd]))
    log(f"topreward_32b lane {lane}/{NL} on GPUs {gs}")
    time.sleep(240)   # let it load before reading free memory again
for p in procs:
    p.wait()
log("topreward_32b scoring lanes finished")
