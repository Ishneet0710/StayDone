#!/bin/bash
. /mnt/nas/ishneet/qplan/roboeval/env.sh
cd $R/repo; V=$R/glue/rollout_v2.py; T="StackTwoBlocks CubeHandover PickSingleBookFromTable LiftPot"
RUN=$R/runs/r2; mkdir -p $RUN
launch(){ # name server n seed_start workers tasks...  (env passed through)
  nm=$1; sv=$2; n=$3; ss=$4; w=$5; shift 5
  .venv-sim/bin/python $V --server ws://localhost:$((8765+sv)) --out $RUN/$nm --tasks $@ --episodes-per-task $n --seed-start $ss \
     --workers $w --envs-per-worker 1 --gpus $sv --best configs/settings.json > $R/logs/r2_$nm.log 2>&1 &
  echo $! > $R/logs/r2_$nm.pid
}
# A: clause-level undo, 3 procs, frames, 1.5x horizon
export CLAMP=1 EXT_FRAC=1.5 HORIZON_EXTRA=0 HOLD_AFTER=0 TRACE_DIR=$RUN/A_trace FRAME_DIR=$RUN/A_frames
launch A0 0 17 1000000 8 $T; launch A1 1 17 1000017 8 $T; launch A2 2 16 1000034 8 $T
# B: hold vs no hold, same seeds, horizon normal+150, no frames
unset FRAME_DIR; export HORIZON_EXTRA=150
export TRACE_DIR=$RUN/B_hold_trace HOLD_AFTER=10 HOLD_STEPS=100; launch Bhold 3 30 2000000 12 $T
export TRACE_DIR=$RUN/B_nohold_trace HOLD_AFTER=0; launch Bnohold 4 30 2000000 12 $T
# C: stochasticity, 3 attempts on the same instance
export TRACE_DIR=$RUN/C_trace HORIZON_EXTRA=0 EXT_FRAC=1.5 HOLD_AFTER=0
.venv-sim/bin/python $V --server ws://localhost:8770 --out $RUN/C --tasks StackTwoBlocks LiftPot --episodes-per-task 6 --repeats-per-seed 3 --seed-start 2500000 --workers 6 --envs-per-worker 1 --gpus 5 --best configs/settings.json > $R/logs/r2_C.log 2>&1 &
echo $! > $R/logs/r2_C.pid
