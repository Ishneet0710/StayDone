#!/bin/bash
# 3 TOPReward-32B prefix lanes on GPU pairs 0,1 / 2,3 / 4,5 (never 6/7)
source /mnt/nas/ishneet/qplan/reward_panel/env.sh
source /mnt/nas/ishneet/qplan/topreward_env/bin/activate
cd /mnt/nas/ishneet/qplan/reward_panel/code
for P in 0,1 2,3 4,5; do
  CUDA_VISIBLE_DEVICES=$P setsid nohup python /mnt/nas/ishneet/qplan/qplan_code/scripts/topreward_prefix.py /mnt/nas/ishneet/qplan/verifier/tp_jobs_train_fresh.json > /mnt/nas/ishneet/logs/topreward_prefix_gpu${P/,/}.log 2>&1 &
  echo "lane $P pid $!"
done
