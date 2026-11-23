#!/bin/bash
# yes/no prefix scoring (FastWAM held-out trial 0, then pi05 held-out trial 0) on a GPU with >= 24 GB free.
L=/mnt/nas/ishneet/logs/prefix_yesno.log
pick() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v need=$1 '$2>=need {print $1; exit}'; }
source /mnt/nas/ishneet/qplan/reward_panel/env.sh; source /mnt/nas/ishneet/qplan/topreward_env/bin/activate
cd /mnt/nas/ishneet/qplan/qplan_code/scripts
for RUN in fastwam_heldout_fixedH pi05_heldout_fixedH; do
  until G=$(pick 24000); [ -n "$G" ]; do sleep 60; done
  echo "[$(date -u)] yesno prefix $RUN on GPU $G" >> $L
  CUDA_VISIBLE_DEVICES=$G python prefix_vlm.py yesno_8b $RUN >> $L 2>&1
done
echo "[$(date -u)] yesno prefix chain done" >> $L
