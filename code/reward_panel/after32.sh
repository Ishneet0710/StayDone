#!/bin/bash
cd /mnt/nas/ishneet/qplan/reward_panel/code
while kill -0 1488442 2>/dev/null || kill -0 1488443 2>/dev/null; do sleep 20; done
source ../env.sh
(bash -c "KINDS=full,chunk,lm0 ./lane.sh 0 topreward_8b:0:1; ./da_lane.sh 0 12 0" > /dev/null 2>&1 &)
(bash -c "KINDS=full,chunk,lm0 ./lane.sh 1 yesno_8b:0:1; ./da_lane.sh 1 12 3" > /dev/null 2>&1 &)
(RP_REVERSE=1 ./da_lane.sh 2 12 1 > /dev/null 2>&1 &)
(RP_REVERSE=1 ./da_lane.sh 3 12 2 > /dev/null 2>&1 &)
