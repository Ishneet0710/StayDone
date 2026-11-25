#!/bin/bash
# G2 undo pilot: 6 rollout processes, one per server (GPU 0-5), 50 eps/task total, no termination on success, horizon 1.5x budget
. /mnt/nas/ishneet/qplan/roboeval/env.sh
cd $R/repo
export FRAME_DIR=$R/runs/g2/frames EXT_FRAC=1.5
N=(9 9 9 9 9 5); OFF=0
for k in 0 1 2 3 4 5; do
  .venv-sim/bin/python $R/glue/rollout_cont.py --server ws://localhost:$((8765+k)) --out $R/runs/g2/p$k --episodes-per-task ${N[$k]} \
    --seed-start $((100000+OFF)) --workers 8 --envs-per-worker 1 --gpus $k --best configs/settings.json > $R/logs/g2_p$k.log 2>&1 &
  echo $! > $R/logs/g2_p$k.pid
  OFF=$((OFF+${N[$k]}))
done
