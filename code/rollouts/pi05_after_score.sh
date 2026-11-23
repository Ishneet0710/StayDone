#!/bin/bash
until grep -q scoring_done /mnt/nas/ishneet/logs/pi05_score_all.log; do sleep 30; done
grep -q FAILED /mnt/nas/ishneet/logs/pi05_score_all.log && { echo "scoring failed"; exit 1; }
source /mnt/nas/ishneet/qplan/env.sh >/dev/null
python /mnt/nas/ishneet/qplan/qplan_code/scripts/pi05_make_filters.py > /mnt/nas/ishneet/logs/pi05_filter2.log 2>&1
cat /mnt/nas/ishneet/qplan/data/rollouts/pi05_fixedH/filters/summary.json
cd /mnt/nas/ishneet/qplan; python3 qplan_code/scripts/pi05_rows.py robometer_4b > /mnt/nas/ishneet/logs/pi05_row_robometer.log 2>&1
