#!/bin/bash
# fixed-horizon (700 steps, no success stop) x3 attempts on the 347 held-out instances with 2 servers; then index + Robometer scoring.
cd /mnt/nas/ishneet/qplan/third_party/openpi
SP=()
for spec in "1 8201" "2 8202"; do set -- $spec
 ( source /mnt/nas/ishneet/qplan/third_party/pi05_env.sh; source .venv/bin/activate
   CUDA_VISIBLE_DEVICES=$1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 python scripts/serve_policy.py --port $2 policy:checkpoint --policy.config pi05_libero --policy.dir /mnt/nas/ishneet/qplan/third_party/openpi_assets/openpi-assets/checkpoints/pi05_libero > /mnt/nas/ishneet/logs/pi05_server_$2.log 2>&1 ) &
 SP+=($!)
done
CP=()
for spec in "1 8201 100" "2 8202 200"; do set -- $spec
 for i in 0 1 2 3 4 5 6; do
 ( source /mnt/nas/ishneet/qplan/env_plus.sh >/dev/null; export QPLAN_CLEAN_PROMPT=1 PYTHONPATH=$PYTHONPATH:/mnt/nas/ishneet/qplan/third_party/openpi/packages/openpi-client/src:/mnt/nas/ishneet/qplan/third_party/pi05_client_deps
   CUDA_VISIBLE_DEVICES=$1 python /mnt/nas/ishneet/qplan/qplan_code/scripts/pi05_rollout.py --mode rollout --trace_only --run pi05_heldout_fixedH --split heldout --trials 3 --port $2 --worker $(($3+i)) >> /mnt/nas/ishneet/logs/pi05_client_heldout_fixedH_w$(($3+i)).log 2>&1 ) &
 CP+=($!)
 done
done
for p in "${CP[@]}"; do wait $p; done
R=/mnt/nas/ishneet/qplan/data/rollouts/pi05_heldout_fixedH
n=$(ls $R/done | wc -l); echo "$(date -u) clients exited, done=$n"
if [ $n -lt 1041 ]; then   # clear stale claims and retry once on server 1
  for c in $R/claims/*; do b=$(basename $c); [ -e $R/done/$b ] || rmdir $c; done
  ( source /mnt/nas/ishneet/qplan/env_plus.sh >/dev/null; export QPLAN_CLEAN_PROMPT=1 PYTHONPATH=$PYTHONPATH:/mnt/nas/ishneet/qplan/third_party/openpi/packages/openpi-client/src:/mnt/nas/ishneet/qplan/third_party/pi05_client_deps
    for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=1 python /mnt/nas/ishneet/qplan/qplan_code/scripts/pi05_rollout.py --mode rollout --trace_only --run pi05_heldout_fixedH --split heldout --trials 3 --port 8201 --worker $((300+i)) >> /mnt/nas/ishneet/logs/pi05_client_heldout_retry.log 2>&1 & done; wait )
fi
for p in "${SP[@]}"; do kill $p; done
echo "$(date -u) rollouts finished: $(ls $R/done | wc -l)"
