#!/bin/bash
# usage: prefix_lane.sh GPU RUN SHARD NSHARDS
source /mnt/nas/ishneet/qplan/reward_panel/env.sh
source /mnt/nas/ishneet/qplan/robometer_env/bin/activate
cd /mnt/nas/ishneet/qplan/qplan_code/scripts
CUDA_VISIBLE_DEVICES=$1 python prefix_robometer.py $2 $3 $4 >> /mnt/nas/ishneet/logs/prefix_robometer_${2}_s$3.log 2>&1
