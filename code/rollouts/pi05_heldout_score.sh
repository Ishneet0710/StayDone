#!/bin/bash
# after held-out triples finish: kill the 2 servers (by listing their PIDs), index, Robometer-4B scoring on 2 lanes (GPUs 1, 2)
until grep -q "rollouts finished" /mnt/nas/ishneet/logs/pi05_heldout_triples.log; do sleep 30; done
for p in $(ps -eo pid,args | grep "serve_policy.py --port 820[12]" | grep -v grep | awk '{print $1}'); do kill $p; done
source /mnt/nas/ishneet/qplan/env.sh >/dev/null
python /mnt/nas/ishneet/qplan/qplan_code/scripts/pi05_make_panel_index.py pi05_heldout_fixedH || exit 1
for lane in 0 1; do
 ( for k in 0 1 2; do
   export RP_BASE=/mnt/nas/ishneet/qplan/data/rollouts/pi05_heldout_fixedH/panel/trial$k RP_OUT=/mnt/nas/ishneet/qplan/data/rollouts/pi05_heldout_fixedH/reward_scores/trial$k
   source /mnt/nas/ishneet/qplan/reward_panel/env.sh; cd /mnt/nas/ishneet/qplan/reward_panel/code; source /mnt/nas/ishneet/qplan/robometer_env/bin/activate
   CUDA_VISIBLE_DEVICES=$((lane+1)) python run_model.py robometer_4b $lane 2 full >> /mnt/nas/ishneet/logs/pi05_heldout_score_l$lane.log 2>&1 || echo "FAILED $k $lane"
   deactivate; done ) &
done
wait
echo heldout_scoring_done
