#!/bin/bash
# (a) yes/no 8B full-episode (with P(yes)) on fastwam_heldout_fixedH, pi05_heldout_fixedH, pi05_fixedH: starts as soon
#     as GPUs with >= 24 GB are free (cheap; needed for the retry table);
# (b) after the TOPReward lanes + official-prompt rows (PIDs as args) and (a): RoboReward-4B, then GVL-8B, full-episode,
#     on the four fixed-horizon runs. Up to 3 lanes, one GPU each.
L=/mnt/nas/ishneet/logs/breadth_scoring.log
cd /mnt/nas/ishneet/qplan/qplan_code
pick() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v need=$1 -v skip="$2" 'BEGIN{split(skip,s,",");for(i in s)sk[s[i]]=1} $2>=need && !($1 in sk) {print $1; exit}'; }
used=""; pids=""
for SH in 0 1 2; do
  until G=$(pick 24000 "$used"); [ -n "$G" ]; do sleep 120; done
  used="$used,$G"
  ( source /mnt/nas/ishneet/qplan/reward_panel/env.sh; source /mnt/nas/ishneet/qplan/topreward_env/bin/activate
    for RUN in fastwam_heldout_fixedH pi05_heldout_fixedH pi05_fixedH; do
      CUDA_VISIBLE_DEVICES=$G python scripts/yesno_full.py $RUN $SH 3 >> /mnt/nas/ishneet/logs/yesno_full_${RUN}_s$SH.log 2>&1; done ) &
  pids="$pids $!"; echo "[$(date -u)] yesno_full lane $SH on GPU $G" >> $L; sleep 180
done
wait $pids; echo "[$(date -u)] yesno_full done" >> $L
for P in "$@"; do while kill -0 $P 2>/dev/null; do sleep 120; done; done
for M in roboreward_4b gvl_8b; do
  echo "[$(date -u)] start $M" >> $L
  used=""; pids=""
  for SH in 0 1 2; do
    until G=$(pick 24000 "$used"); [ -n "$G" ]; do sleep 120; done
    used="$used,$G"
    ( for RUN in fastwam_heldout_fixedH pi05_heldout_fixedH fresh_fixedH pi05_fixedH; do for K in 0 1 2; do
        RUN=$RUN SH=$SH NS=3 scripts/score_fresh.sh $G $M $K; done; done ) &
    pids="$pids $!"; echo "[$(date -u)] $M lane $SH on GPU $G" >> $L; sleep 180
  done
  wait $pids
  echo "[$(date -u)] done $M" >> $L
done
