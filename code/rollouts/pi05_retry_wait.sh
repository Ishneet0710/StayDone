#!/bin/bash
until grep -q scoring_done /mnt/nas/ishneet/logs/pi05_score_all.log; do sleep 30; done
source /mnt/nas/ishneet/qplan/env.sh >/dev/null
python /mnt/nas/ishneet/qplan/qplan_code/scripts/pi05_retry_table.py > /mnt/nas/ishneet/logs/pi05_retry_table.log 2>&1
