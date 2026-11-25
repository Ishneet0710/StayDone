#!/bin/bash
# Collection: GPUs 0-3, 4 servers x 10 workers = 40 sim workers. Per shard k: test (3 attempts) -> train -> val.
. /mnt/nas/ishneet/qplan/roboeval/env.sh
cd $R/repo; V=$R/glue/rollout_v2.py; C=$R/runs/coll
export CLAMP=1 EXT_FRAC=1.5 HORIZON_EXTRA=0 HOLD_AFTER=0
TEST_N=(13 13 12 12); TEST_O=(0 13 26 38); VAL_N=(7 6 6 6); VAL_O=(0 7 13 19)
k=$1
run(){ split=$1; n=$2; ss=$3; rep=$4
  export TRACE_DIR=$C/$split/trace FRAME_DIR=$C/$split/frames
  .venv-sim/bin/python $V --server ws://localhost:$((8765+k)) --out $C/$split/s$k --episodes-per-task $((n*rep)) --repeats-per-seed $rep \
    --seed-start $ss --workers 10 --envs-per-worker 1 --gpus $k --best configs/settings.json > $R/logs/coll_${split}_s$k.log 2>&1
  echo "$split s$k exit $?" >> $R/logs/coll_status.txt
}
run test ${TEST_N[$k]} $((3020000+${TEST_O[$k]})) 3
run train 25 $((3000000+25*k)) 1
run val ${VAL_N[$k]} $((3010000+${VAL_O[$k]})) 1
