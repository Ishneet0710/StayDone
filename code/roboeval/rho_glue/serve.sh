#!/bin/bash
# usage: serve.sh GPU PORT
. /mnt/nas/ishneet/qplan/roboeval/rho/env.sh; source $RHO/venvs/rho/bin/activate
export CUDA_VISIBLE_DEVICES=$1 RHO_PORT=$2
export PYTHONPATH=$RHO/src/rhobotics/environments/roboeval:$RHO/glue
cd $RHO
exec python glue/rho_server.py --config_path=$RHO/src/rhobotics/environments/roboeval/configs/eval_ee_6d_pos.yaml \
  --pretrained_checkpoint=$RHO/ckpt/rho-roboeval --record_videos=false --output_dir=$RHO/tmp/srv
