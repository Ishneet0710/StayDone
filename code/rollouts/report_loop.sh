#!/bin/bash
# Refresh the rounds table in MORNING_REPORT.md every 10 min while either oracle orchestrator runs.
while kill -0 $1 2>/dev/null || kill -0 $2 2>/dev/null; do
  /mnt/nas/ishneet/qplan/FastWAM/.venv/bin/python /mnt/nas/ishneet/qplan/qplan_code/scripts/report_rounds.py
  sleep 600
done
/mnt/nas/ishneet/qplan/FastWAM/.venv/bin/python /mnt/nas/ishneet/qplan/qplan_code/scripts/report_rounds.py
