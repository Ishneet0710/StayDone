#!/bin/bash
# Bridging rows with OFFICIAL LIBERO-Plus prompts (QPLAN_CLEAN_PROMPT unset) on the 347 held-out instances.
L=/mnt/nas/ishneet/logs/officialprompt.log; C=/mnt/nas/ishneet/qplan/qplan_code/scripts
pick() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v need=$1 '$2>=need {print $1; exit}'; }
# (2) pi0.5 frozen, official prompts (its own driver: server + 5 clients)
( cd /mnt/nas/ishneet/qplan && python3 -c "
import sys; sys.path.insert(0, 'qplan_code/scripts'); import pi05_driver as D
D.serve_and_run([('eval', 'pi05_eval_frozen_officialprompt', 'heldout', 5, '--official_prompt', 347)], 'pi05_libero', D.CKPT0, 8221, tag='frozen official prompt')
" >> $L 2>&1; echo "[$(date -u)] pi05 official-prompt eval finished" >> $L ) &
# (1) FastWAM frozen, official prompts: cache the official prompt contexts, then the standard eval
(
  source /mnt/nas/ishneet/qplan/env_plus.sh >/dev/null; unset QPLAN_CLEAN_PROMPT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  until G=$(pick 30000); [ -n "$G" ]; do sleep 60; done
  echo "[$(date -u)] precompute official prompts on GPU $G" >> $L
  CUDA_VISIBLE_DEVICES=$G python $C/precompute_prompts.py /mnt/nas/ishneet/qplan/data/splits/heldout_tasks.txt >> $L 2>&1 \
  && python $C/eval_ckpt.py aoft_eval_frozen_officialprompt none >> $L 2>&1
) &
wait
