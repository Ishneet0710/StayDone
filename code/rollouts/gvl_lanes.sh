#!/bin/bash
# GVL-8B full-episode scoring, 4 shards; each shard starts on a GPU (not 2/5) with >= 22 GB free when one frees up.
L=/mnt/nas/ishneet/logs/breadth_scoring.log; cd /mnt/nas/ishneet/qplan/qplan_code
pick() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v skip="$1" 'BEGIN{split(skip,s,",");for(i in s)sk[s[i]]=1} $2>=22000 && $1!=2 && $1!=5 && !($1 in sk) {print $1; exit}'; }
used=""
for SH in 0 1 2 3; do
  until G=$(pick "$used"); [ -n "$G" ]; do sleep 120; done
  used="$used,$G"
  ( for RUN in fastwam_heldout_fixedH pi05_heldout_fixedH fresh_fixedH pi05_fixedH; do for K in 0 1 2; do
      RUN=$RUN SH=$SH NS=4 scripts/score_fresh.sh $G gvl_8b $K; done; done
    echo "[$(date -u)] gvl_8b shard $SH done" >> $L ) &
  echo "[$(date -u)] gvl_8b shard $SH/4 on GPU $G" >> $L; sleep 180
done
wait; echo "[$(date -u)] gvl scoring done" >> $L
