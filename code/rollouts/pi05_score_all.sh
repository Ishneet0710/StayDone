#!/bin/bash
G=${1:-0}
for k in 0 1 2; do
 export RP_BASE=/mnt/nas/ishneet/qplan/data/rollouts/pi05_fixedH/panel/trial$k RP_OUT=/mnt/nas/ishneet/qplan/data/rollouts/pi05_fixedH/reward_scores/trial$k
 source /mnt/nas/ishneet/qplan/reward_panel/env.sh; cd /mnt/nas/ishneet/qplan/reward_panel/code; source /mnt/nas/ishneet/qplan/robometer_env/bin/activate
 CUDA_VISIBLE_DEVICES=$G python run_model.py robometer_4b 0 1 full >> /mnt/nas/ishneet/logs/pi05_score_trial$k.log 2>&1 || echo "trial $k FAILED"
 deactivate
done
echo scoring_done
