#!/bin/bash
# (1) stay-done fixed-horizon held-out passes for the oracle and unfiltered checkpoints;
# (2) in parallel: "oracle + demos" control row (train when 2 GPUs >= 40 GB free, then standard held-out eval).
source /mnt/nas/ishneet/qplan/env_plus.sh >/dev/null; export QPLAN_CLEAN_PROMPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/mnt/nas/ishneet/qplan/qplan_code/scripts; CK=/mnt/nas/ishneet/qplan/data/aoft_ckpts; L=/mnt/nas/ishneet/logs/fastwam_final_jobs.log
( python $C/eval_ckpt.py aoft_fixedH_oracle $CK/oracle/action_expert_step3000.pt --fixed_horizon >> $L 2>&1
  python $C/eval_ckpt.py aoft_fixedH_unfiltered $CK/unfiltered/action_expert_step3000.pt --fixed_horizon >> $L 2>&1 ) &
(
  until P=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>=40000 {print $1}' | head -2 | paste -sd,); [ "$(echo $P | tr ',' ' ' | wc -w)" = 2 ]; do sleep 120; done
  echo "[$(date -u)] train oracle_demos on GPUs $P" >> $L
  CUDA_VISIBLE_DEVICES=$P torchrun --nproc_per_node 2 --master_port 29791 $C/aoft_train.py --runs fresh_fixedH \
     --filter learned --reward_file /mnt/nas/ishneet/qplan/data/rollouts/fresh_fixedH/filters/oracle.json \
     --demo_dir /mnt/nas/ishneet/qplan/data/demos/libero10 --demo_frac 0.5 --replan_only --prefix_len 10 \
     --steps 1000 --bs 32 --lr 1e-5 --save_every 1000 --out $CK/oracle_demos >> /mnt/nas/ishneet/logs/aoft_train_oracle_demos.log 2>&1 \
  && python $C/eval_ckpt.py aoft_eval_oracle_demos $CK/oracle_demos/action_expert_step1000.pt >> $L 2>&1
) &
wait
