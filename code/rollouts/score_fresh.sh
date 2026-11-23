#!/bin/bash
# usage: score_fresh.sh GPUS MODEL TRIAL   -> reward_panel run_model.py (kind=full) on fresh fixed-horizon trial TRIAL
G=$1; M=$2; K=$3
source /mnt/nas/ishneet/qplan/reward_panel/env.sh
cd /mnt/nas/ishneet/qplan/reward_panel/code
case $M in robometer*) source /mnt/nas/ishneet/qplan/robometer_env/bin/activate;; *) source /mnt/nas/ishneet/qplan/topreward_env/bin/activate;; esac
RUN=${RUN:-fresh_fixedH}; SH=${SH:-0}; NS=${NS:-1}
export RP_BASE=/mnt/nas/ishneet/qplan/data/rollouts/$RUN/panel/trial$K
export RP_OUT=/mnt/nas/ishneet/qplan/data/rollouts/$RUN/reward_scores/trial$K
CUDA_VISIBLE_DEVICES=$G python run_model.py $M $SH $NS full > /mnt/nas/ishneet/logs/aoft_score_${RUN}_${M}_trial${K}_s${SH}.log 2>&1
