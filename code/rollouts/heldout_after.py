"""After the held-out fixed-horizon rollouts finish (driver PID argv[1]): index them for the panel, then run on free
GPUs (by free memory; never touching other users' processes):
  1. Robometer-4B full-episode scoring (panel run_model.py, kind=full), all 3 trials, one GPU
  2. Robometer-4B prefix scoring (t = 50..700 step 50), 3 lanes: held-out first, then fresh_fixedH
  3. TOPReward-32B full-episode scoring, 3 lanes x 2 GPUs (each lane loops over the 3 trials with its shard)
Logs: /mnt/nas/ishneet/logs/heldout_after.log (+ per-job logs)."""
import os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_rounds import gpu_mem_free, log  # noqa: E402

DRV = int(sys.argv[1])
RUN = "fastwam_heldout_fixedH"
C = "/mnt/nas/ishneet/qplan/qplan_code/scripts"
PY = "/mnt/nas/ishneet/qplan/FastWAM/.venv/bin/python"
while Path(f"/proc/{DRV}").exists():
    time.sleep(60)
subprocess.run([PY, f"{C}/make_panel_index.py", RUN], stdout=open("/mnt/nas/ishneet/logs/heldout_after.log", "a"),
               stderr=subprocess.STDOUT)
log("held-out rollouts finished; index written")


def grab(n, need_mb, avoid=()):
    while True:
        free = [g for g, mb in sorted(gpu_mem_free().items(), key=lambda x: -x[1]) if mb >= need_mb and g not in avoid]
        if len(free) >= n:
            return free[:n]
        time.sleep(60)


procs = []
def launch(cmd, gpus, tag):
    log(f"{tag} on GPU(s) {gpus}")
    procs.append(subprocess.Popen(["bash", "-c", cmd]))
    time.sleep(150)     # let it allocate before the next free-memory reading

g = grab(1, 16000)
launch(f"for K in 0 1 2; do RUN={RUN} {C}/score_fresh.sh {g[0]} robometer_4b $K; done", g, "robometer full")
for sh in range(3):
    g = grab(1, 16000)
    launch(f"{C}/prefix_lane.sh {g[0]} {RUN} {sh} 3 && {C}/prefix_lane.sh {g[0]} fresh_fixedH {sh} 3", g, f"prefix lane {sh}")
for sh in range(3):
    g = grab(2, 40000)
    launch(f"for K in 0 1 2; do RUN={RUN} SH={sh} NS=3 {C}/score_fresh.sh {g[0]},{g[1]} topreward_32b $K; done",
           g, f"topreward lane {sh}")
for p in procs:
    p.wait()
log("held-out scoring chain finished")
