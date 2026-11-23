#!/bin/bash
# da_lane.sh GPU B shard1 shard2 ...   (4 shards total)
G=$1; B=$2; shift 2
source /mnt/nas/ishneet/qplan/reward_panel/env.sh; source /mnt/nas/ishneet/qplan/topreward_env/bin/activate
cd /mnt/nas/ishneet/qplan/reward_panel/code
for s in $@; do CUDA_VISIBLE_DEVICES=$G python run_da_batch.py $s 4 $B > /mnt/nas/ishneet/logs/panel_da_batch_$s.log 2>&1; done
