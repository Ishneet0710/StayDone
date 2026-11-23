#!/bin/bash
# TOPReward-32B prefix scoring (FastWAM held-out trial 0, t=100..700 step 100), after the held-out TOPReward
# full-episode lanes (heldout_after.py PID $1) finish; up to 3 lanes x 2 GPUs with >= 40 GB free each.
L=/mnt/nas/ishneet/logs/prefix_topreward.log
while kill -0 $1 2>/dev/null; do sleep 120; done
source /mnt/nas/ishneet/qplan/reward_panel/env.sh; source /mnt/nas/ishneet/qplan/topreward_env/bin/activate
cd /mnt/nas/ishneet/qplan/qplan_code/scripts
pair() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>=40000 {print $1}' | head -2 | paste -sd,; }
for SH in 0 1 2; do
  until P=$(pair); [ "$(echo $P | tr ',' ' ' | wc -w)" = 2 ]; do sleep 120; done
  echo "[$(date -u)] topreward prefix lane $SH on GPUs $P" >> $L
  (CUDA_VISIBLE_DEVICES=$P python prefix_vlm.py topreward_32b fastwam_heldout_fixedH $SH 3 >> ${L%.log}_s$SH.log 2>&1 &)
  sleep 300
done
