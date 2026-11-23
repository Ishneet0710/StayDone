#!/bin/bash
# waits for the manually scaled-out rollout/eval clients, cleans stale claims, retries, kills servers, then runs score+filter (driver B continues train -> eval)
R=/mnt/nas/ishneet/qplan/data/rollouts
nd(){ ls $R/$1/done 2>/dev/null | wc -l; }
alive(){ pgrep -f "pi05_rollout.py" >/dev/null; }   # NOTE: run from a script file (not a tool shell)
while true; do
  while alive; do sleep 30; done
  if [ $(nd pi05_fixedH) -ge 1059 ] && [ $(nd pi05_eval_frozen) -ge 347 ]; then break; fi
  echo "$(date -u) incomplete ($(nd pi05_fixedH), $(nd pi05_eval_frozen)); clearing stale claims and retrying"
  for run in pi05_fixedH pi05_eval_frozen; do for c in $R/$run/claims/*; do n=$(basename $c); [ -e $R/$run/done/$n ] || rmdir $c; done; done
  ( source /mnt/nas/ishneet/qplan/env_plus.sh >/dev/null; export QPLAN_CLEAN_PROMPT=1 PYTHONPATH=$PYTHONPATH:/mnt/nas/ishneet/qplan/third_party/openpi/packages/openpi-client/src:/mnt/nas/ishneet/qplan/third_party/pi05_client_deps
    CUDA_VISIBLE_DEVICES=1 python /mnt/nas/ishneet/qplan/qplan_code/scripts/pi05_rollout.py --mode rollout --run pi05_fixedH --split train --trials 3 --port 8193 --worker 30 >> /mnt/nas/ishneet/logs/pi05_client_retry.log 2>&1 &
    CUDA_VISIBLE_DEVICES=1 python /mnt/nas/ishneet/qplan/qplan_code/scripts/pi05_rollout.py --mode eval --run pi05_eval_frozen --split heldout --port 8193 --worker 31 >> /mnt/nas/ishneet/logs/pi05_client_retry.log 2>&1 & wait )
done
echo "$(date -u) rollouts+eval complete"
for p in 3555843 3698382 3698405; do kill $p; done
cd /mnt/nas/ishneet/qplan && python3 qplan_code/scripts/pi05_driver.py score filter
echo "$(date -u) score+filter done"
