#!/bin/bash
# After the rollout driver exits: final index + filters, then refresh filters every 5 min until all learned rows exist.
DRV=$1
C=/mnt/nas/ishneet/qplan/qplan_code; PY=/mnt/nas/ishneet/qplan/FastWAM/.venv/bin/python; L=/mnt/nas/ishneet/logs/aoft_filters.log
while kill -0 $DRV 2>/dev/null; do sleep 60; done
echo "[$(date -u)] rollouts finished; building filters" >> $L
while true; do
  $PY $C/scripts/make_panel_index.py >> $L 2>&1
  $PY $C/scripts/make_filters.py > /tmp/qplan_filters_summary.json 2>> $L
  n=$(grep -c "not scored yet" /tmp/qplan_filters_summary.json)
  echo "[$(date -u)] filters written; learned rows still unscored: $n" >> $L
  [ "$n" = "0" ] && break
  sleep 300
done
cat /tmp/qplan_filters_summary.json >> $L
