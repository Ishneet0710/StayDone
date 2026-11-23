"""Robometer-4B prefix scoring (t=50..700 step 50, only frames <= t) of pi05_heldout_fixedH (first) then pi05_fixedH, up to 3 concurrent shards,
each on any GPU with >= 18 GB free (+4.5 GB headroom). Heldout waits for its panel index (written after the triples finish). Resumable."""
import os, subprocess, sys, time
sys.path.insert(0, "/mnt/nas/ishneet/qplan/qplan_code/scripts")
from oracle_rounds import gpu_mem_free, log
D = "/mnt/nas/ishneet/qplan/data/rollouts"
NS, MAXC = 3, 3
tasks = [(run, k, s) for run in ("pi05_heldout_fixedH", "pi05_fixedH") for k in range(3) for s in range(NS)]
running, taken = [], {}
def ready(run):
    if "train random on GPU" not in open("/mnt/nas/ishneet/logs/pi05_row_random.log").read(): return False   # random LoRA row has priority for GPUs
    if run == "pi05_fixedH": return True
    return "heldout_scoring_done" in open("/mnt/nas/ishneet/logs/pi05_heldout_score.log").read()
while tasks or running:
    running = [(p, g) for p, g in running if p.poll() is None]
    nxt = next((t for t in tasks if ready(t[0])), None)
    if nxt and len(running) < MAXC:
        busy = {g for _, g in running}
        free = [g for g, mb in sorted(gpu_mem_free().items(), key=lambda x: -x[1]) if mb >= 18000 + 4500 and g not in busy]
        if free:
            time.sleep(45)
            if gpu_mem_free()[free[0]] >= 22500:
                run, k, s = nxt; tasks.remove(nxt); g = free[0]
                cmd = ("source /mnt/nas/ishneet/qplan/reward_panel/env.sh; cd /mnt/nas/ishneet/qplan/reward_panel/code; source /mnt/nas/ishneet/qplan/robometer_env/bin/activate; "
                       f"RP_BASE={D}/{run}/panel/trial{k} RP_OUT={D}/{run}/reward_scores/trial{k} CUDA_VISIBLE_DEVICES={g} python run_prefix.py {s} {NS} >> /mnt/nas/ishneet/logs/pi05_prefix_{run}_t{k}_s{s}.log 2>&1")
                running.append((subprocess.Popen(["bash", "-c", cmd]), g)); log(f"prefix {run} trial{k} shard{s} on GPU {g}"); time.sleep(120)
            continue
    time.sleep(30)
log("prefix scoring all done")
