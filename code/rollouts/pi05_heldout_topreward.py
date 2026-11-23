"""TOPReward-32B full-episode scoring of pi05_heldout_fixedH (3 trials x 347), up to 3 lanes (run_model.py shards
of 3) x 2 GPUs. A lane starts only when >= 4 GPUs have >= 40 GB free (it takes 2 and leaves 2 for the verifier
agent's fresh-test-set rollouts, which have priority). Resumable; never touches other jobs."""
import subprocess, sys, time
sys.path.insert(0, "/mnt/nas/ishneet/qplan/qplan_code/scripts")
from oracle_rounds import gpu_mem_free, log

procs = []
for lane in range(3):
    prev = None
    while True:
        free = [g for g, mb in sorted(gpu_mem_free().items(), key=lambda x: -x[1]) if mb >= 40000]
        if len(free) >= 4 and prev == free[:2]:
            break
        prev = free[:2] if len(free) >= 4 else None
        time.sleep(60)
    gs = ",".join(map(str, free[:2]))
    cmd = ("cd /mnt/nas/ishneet/qplan/qplan_code; for K in 0 1 2; do "
           f"RUN=pi05_heldout_fixedH SH={lane} NS=3 scripts/score_fresh.sh {gs} topreward_32b $K; done")
    procs.append(subprocess.Popen(["bash", "-c", cmd]))
    log(f"pi05_heldout topreward lane {lane} on GPUs {gs}")
    time.sleep(300)
for p in procs:
    p.wait()
log("pi05_heldout topreward scoring done")
