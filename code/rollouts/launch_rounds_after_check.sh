#!/bin/bash
# Waits for the held-out check (pid $1) to finish successfully, then launches the two sharp-selection oracle arms.
CHECK_PID=$1
LOG=/mnt/nas/ishneet/logs/qplan_heldout_check.log
while kill -0 "$CHECK_PID" 2>/dev/null; do sleep 60; done
if ! grep -q "held-out check done" "$LOG"; then
  echo "[$(date -u)] held-out check did not finish cleanly; NOT launching rounds" >> /mnt/nas/ishneet/logs/qplan_oracle_rounds.log
  exit 1
fi
source /mnt/nas/ishneet/qplan/env_plus.sh >/dev/null
export QPLAN_CLEAN_PROMPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/mnt/nas/ishneet/qplan/qplan_code
Q=/mnt/nas/ishneet/qplan/data/q_ckpts/offline/q_final.pt
echo "[$(date -u)] launching oracle rounds: argmax arm and lambda=0.01 arm" >> /mnt/nas/ishneet/logs/qplan_oracle_rounds.log
nohup python $C/scripts/oracle_rounds.py --exp oracle_argmax --mode argmax --init_q $Q \
  >> /mnt/nas/ishneet/logs/qplan_oracle_rounds_argmax.log 2>&1 &
echo "oracle_argmax pid $!" >> /mnt/nas/ishneet/logs/qplan_oracle_rounds.log
sleep 90
nohup python $C/scripts/oracle_rounds.py --exp oracle_qw001 --mode qweighted --lam 0.01 --init_q $Q \
  >> /mnt/nas/ishneet/logs/qplan_oracle_rounds_qw001.log 2>&1 &
echo "oracle_qw001 pid $!" >> /mnt/nas/ishneet/logs/qplan_oracle_rounds.log
