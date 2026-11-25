#!/bin/bash
# usage: run_collect.sh k   (k=0 -> GPU4 server port 8800, k=1 -> GPU5 port 8801), 8 sim workers each = 16 total.
# Order per shard: test (3 attempts) -> train -> val. Seeds = start + task_index*100000 + instance. Fresh env per episode (FRESH=1).
. /mnt/nas/ishneet/qplan/roboeval/rho/env.sh
k=$1; C=$RHO/runs/coll; mkdir -p $C; GPU=$((4+k)); PORT=$((8800+k))
export MODE=cont EXT_FRAC=1.5 HORIZON_EXTRA=0 HOLD_AFTER=0 FRESH=1
TEST_N=(25 25); TEST_O=(0 25); TRAIN_N=(50 50); TRAIN_O=(0 50); VAL_N=(12 13); VAL_O=(0 12)
run(){ split=$1; n=$2; off=$3; ss=$4; rep=$5; wb=$6
  export TRACE_DIR=$C/$split/trace FRAME_DIR=$C/$split/frames
  $RHO/client.sh $GPU --port $PORT --episodes-per-task $n --ep-offset $off --repeats-per-seed $rep --seed-start $ss --workers 8 --wid-base $wb --out $C/$split > $RHO/logs/coll_${split}_s$k.log 2>&1
  echo "$split s$k exit $? $(date +%T)" >> $RHO/logs/coll_status.txt
}
run test ${TEST_N[$k]} ${TEST_O[$k]} 5020000 3 $((k*8))
run train ${TRAIN_N[$k]} ${TRAIN_O[$k]} 5000000 1 $((k*8))
run val ${VAL_N[$k]} ${VAL_O[$k]} 5010000 1 $((k*8))
