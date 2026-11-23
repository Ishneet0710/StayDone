#!/bin/bash
# yes/no-judge scoring after the rollout driver exits, on any GPU (not 6/7) with >= 24 GB free.
DRV=$1; C=/mnt/nas/ishneet/qplan/qplan_code; PY=/mnt/nas/ishneet/qplan/FastWAM/.venv/bin/python
L=/mnt/nas/ishneet/logs/aoft_score_loop_yesno_8b.log
while kill -0 $DRV 2>/dev/null; do sleep 60; done
while true; do
  G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1!=6 && $1!=7 && $2>=24000 {print $1; exit}')
  [ -n "$G" ] && break; sleep 60
done
echo "[$(date -u)] yes/no scoring on GPU $G" >> $L
$PY $C/scripts/make_panel_index.py >> $L 2>&1
for K in 0 1 2; do $C/scripts/score_fresh.sh $G yesno_8b $K; tail -1 /mnt/nas/ishneet/logs/aoft_score_yesno_8b_trial${K}.log >> $L; done
echo "[$(date -u)] yes/no scoring finished" >> $L
