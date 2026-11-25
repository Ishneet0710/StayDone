#!/bin/bash
# usage: [ENV=...] client.sh GPU_FOR_RENDER ARGS...   (env passes through)
. /mnt/nas/ishneet/qplan/roboeval/rho/env.sh; source $RHO/venvs/rho/bin/activate
export RHO_ENVDIR=$RHO/src/rhobotics/environments/roboeval PYTHONPATH=$RHO/glue:$RHO/src/rhobotics/environments/roboeval
export CUDA_VISIBLE_DEVICES=$1; shift
exec python $RHO/glue/rollout_rho.py "$@"
