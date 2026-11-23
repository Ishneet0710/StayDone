#!/bin/bash
# usage: lane.sh GPUS "model:shard:nshards model:shard:nshards ..."   kinds default full,chunk,lm0
G=$1; shift
source /mnt/nas/ishneet/qplan/reward_panel/env.sh
cd /mnt/nas/ishneet/qplan/reward_panel/code
for spec in $@; do
  IFS=: read m sh ns <<< "$spec"
  case $m in robometer*) source /mnt/nas/ishneet/qplan/robometer_env/bin/activate;; *) source /mnt/nas/ishneet/qplan/topreward_env/bin/activate;; esac
  CUDA_VISIBLE_DEVICES=$G python run_model.py $m $sh $ns ${KINDS:-full,chunk,lm0} > /mnt/nas/ishneet/logs/panel_${m}_s${sh}.log 2>&1
  deactivate
done
