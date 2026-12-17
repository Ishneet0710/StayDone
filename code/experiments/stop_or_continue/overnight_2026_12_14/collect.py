"""Generate a study-specific PBS driver from the verified pending-plan collector."""
from pathlib import Path
import hashlib

HERE = Path(__file__).resolve().parent
PIN = "f2d62e38b4fe4f86987f217cf31da75cc136a274f9b5cc6ef44b4ec25ac07850"
assert hashlib.sha256((HERE / 'protocol.json').read_bytes()).hexdigest() == PIN
s = (HERE.parent / 'nscc_roboeval_plan_smoke.pbs').read_text()
s = s[:s.index('if [[ "$mode" == development ]]; then\n    kill "$policy_pid"')]
s = s[:s.index('mode=${STAYDONE_PLAN_MODE')] + '''mode=study850
case "$family" in
    CubeHandover|StackTwoBlocks|PickSingleBookFromTable|LiftTray) ;;
    *) exit 2 ;;
esac
first_seed=8500000
episodes=16
workers=8
horizon_multiplier=1.0
protocol="$stage/overnight_2026_12_14/protocol.json"
test "$(sha256sum "$protocol" | cut -d' ' -f1)" = ''' + PIN + '\n' + s[s.index('output="$root/runs/roboeval-pending-plan-'):]
s = s.replace('staydone_plan_smoke','sd850_collect').replace('walltime=00:40:00','walltime=01:00:00')
s = s.replace('[[ "$mode" == replication || "$mode" == release_history ]]','[[ "$mode" == study850 ]]')
s = s.replace('mkdir -p "$output"', 'mkdir "$output"')
s = s.replace('--record-cameras head\n', '--record-cameras head left_wrist right_wrist\n')
assert '--record-cameras head left_wrist right_wrist\n' in s
assert s.count('== study850') == 2 and 'rollout_plans.py' in s
print(s, end='')
