#!/bin/bash
# Inspect an existing authenticated ASPIRE2B session. Never log in or submit a job.
set -eu
sock="$HOME/.ssh/staydone-nscc.sock"
host=shailesh@aspire2b.nscc.sg
opts=(-S "$sock" -o ControlMaster=no -o BatchMode=yes -o ProxyCommand=/usr/bin/false
      -o ForwardAgent=no -o ForwardX11=no -o ClearAllForwardings=yes)
if ! ssh "${opts[@]}" -O check "$host"; then
    echo "No active StayDone SSH connection. See the NSCC instructions in the project README." >&2
    exit 1
fi
ssh "${opts[@]}" -T "$host" 'bash -s' <<'CHECK'
set -eo pipefail
echo "Remote command execution confirmed"
hostname
date
cd /scratch/users/nus/shailesh/staydone
pwd
qstat -Q R49211
qstat -Qf R49211 | awk '/enabled =|started =|state_count =|resources_(assigned|available|max).ngpus =/'
if command -v pbs_rstat >/dev/null; then
    pbs_rstat -f R49211 | awk '/reserve_(state|start|end) =|Resource_List.(ngpus|select) =|queue =/' ||
        echo "Could not confirm the reservation details" >&2
fi
qstat -u "$USER" | awk 'NR<=5 || /sd8|[Ss]tay[Dd]one|roboeval/'
CHECK
