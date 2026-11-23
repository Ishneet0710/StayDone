#!/bin/bash
# Incremental reward scoring of the fresh rollouts: every 5 min re-index finished episodes and score new ones.
# usage: score_loop.sh MODEL GPUS ROLLOUT_DRIVER_PID     (exits after a final pass once the driver is gone)
M=$1; G=$2; DRV=$3
C=/mnt/nas/ishneet/qplan/qplan_code
PY=/mnt/nas/ishneet/qplan/FastWAM/.venv/bin/python
while true; do
  alive=0; kill -0 $DRV 2>/dev/null && alive=1
  $PY $C/scripts/make_panel_index.py >> /mnt/nas/ishneet/logs/aoft_score_loop_${M}.log 2>&1
  for K in 0 1 2; do
    [ -d /mnt/nas/ishneet/qplan/data/rollouts/fresh_fixedH/panel/trial$K ] && $C/scripts/score_fresh.sh $G $M $K
    tail -1 /mnt/nas/ishneet/logs/aoft_score_${M}_trial${K}.log >> /mnt/nas/ishneet/logs/aoft_score_loop_${M}.log 2>/dev/null
  done
  echo "[$(date -u)] pass done (driver alive=$alive)" >> /mnt/nas/ishneet/logs/aoft_score_loop_${M}.log
  [ $alive = 0 ] && break
  sleep 300
done
echo "[$(date -u)] scoring loop finished" >> /mnt/nas/ishneet/logs/aoft_score_loop_${M}.log
