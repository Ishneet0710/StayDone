#!/bin/bash
# RoboReward-4B and GVL-8B full-episode scoring (panel run_model.py, kind=full) on the four fixed-horizon runs,
# 4 shards each, one RoboReward + one GVL shard per GPU on the given GPUs.
L=/mnt/nas/ishneet/logs/breadth_scoring.log; cd /mnt/nas/ishneet/qplan/qplan_code
GPUS=($@); NS=${#GPUS[@]}
for M in roboreward_4b gvl_8b; do
  for SH in $(seq 0 $((NS-1))); do
    G=${GPUS[$SH]}
    ( for RUN in fastwam_heldout_fixedH pi05_heldout_fixedH fresh_fixedH pi05_fixedH; do for K in 0 1 2; do
        RUN=$RUN SH=$SH NS=$NS scripts/score_fresh.sh $G $M $K; done; done
      echo "[$(date -u)] $M shard $SH done" >> $L ) &
    echo "[$(date -u)] $M shard $SH/$NS on GPU $G" >> $L
  done
  sleep 120
done
wait; echo "[$(date -u)] breadth scoring done" >> $L
