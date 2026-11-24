#!/bin/bash
# wait until GPUs 0-3 have <6 GB used (twice, 60 s apart), then add workers. Only touches GPUs 0-3.
cd /mnt/nas/ishneet/qplan/breadth/code
free4() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1<4 && $2>6000 {bad=1} END{exit bad}'; }
while true; do if free4; then sleep 60; if free4; then break; fi; fi; sleep 60; done
echo "GPUs 0-3 free at $(date -u)"
B=/mnt/nas/ishneet/qplan/breadth
nohup python3 launch.py --policy oft --gpus 0 --clients 4 --base_port 8360 --suites libero_goal --label oft_libero_goal > $B/logs/full_oft_libero_goal_b.log 2>&1 &
nohup python3 launch.py --policy oft --gpus 1 --clients 4 --base_port 8380 --suites libero_10 --label oft_libero_10 > $B/logs/full_oft_libero_10_b.log 2>&1 &
nohup python3 launch.py --policy fastwam --gpus 0,1,2 --clients 1 --reverse > $B/logs/full_fastwam_g012.log 2>&1 &
nohup python3 launch.py --policy pi05 --gpus 3 --clients 6 --reverse > $B/logs/full_pi05_g3.log 2>&1 &
wait

