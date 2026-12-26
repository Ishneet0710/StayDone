# CALVIN: does the next skill change the choice?

Protocol for part 4 of the [plan](../../../README.md). Run it with the [driver](driver.py).

**Pilot result, 26 December 2026: no reversal in eight starts.** All [120 branches](results/pilot_2026-12-26.jsonl) still
held the block at transfer, and replays from the saved grasp were exact. The drawer worked in 60 of 60 branches and
stacking in 48 of 60. All 12 failures were the large pink block in two starts, whatever the handoff rule. This is a weak
test: seven of the eight lifts ended with at most one command left, so the rules were nearly the same choice. In the
eighth, with 16 left, every rule worked and finishing the lift only cost time. The pilot does not support a claim that the
next skill changes when to hand off.

Use [X-VLA ABC→D](https://huggingface.co/2toINF/X-VLA-Calvin-ABC_D) and its [inference wrapper](xvla_local.py). The [catalog](development_cases.csv) describes symbolic tasks. The eight development starts use seeds 1701–1708 and stay separate from official evaluation chains.

The [eight starts and queue rules](pilot.py) are fixed. Start with reset 1701 and check both destinations from clean grasps.

1. Allow 160 controls to lift the selected block. At the first qualifying lift, save the full state, camera history, command-based proprioception and unissued actions. Count missed lifts as failed starts. Verify identical observations and controls on replay.
2. From that same grasp, request **stack the block** or **put it in the drawer**. For each destination, execute zero, half rounded up, or all of the remaining lift commands before querying the new skill. Reuse identical prefixes and match random draws by successor query. This gives at most 48 initial executions.
3. From each distinct prefix endpoint, separately hold for 30 controls and check whether the correct block remains grasped. This adds at most 24 holds shared across destinations. Start the next skill from the unheld snapshot. A stationary hold is a diagnostic and must never delay a successor branch.
4. Give every successor branch 160 controls from the common trigger, including the old commands. Require the correct block to be held at transfer. At first placement success, repeat the last pose and gripper command for 15 evaluation steps and check the same block again.
5. Report ordered success per start, rescues, harms, invalid transfers and execution time. A reversal requires at least one winning prefix for each destination and no winning prefix in common. Repeat each apparent reversal with four new draws. Check whether the choice changes even among prefixes that pass the hold. This pilot uses simulator triggers and cannot establish autonomous switching.

**Decision.** Compare immediate clearing, the original queue behavior, a single fixed rule, a rule per destination, and gripper or velocity cues. Check whether waiting for the same duration explains a gain. If one rule works, test it on fresh layouts. Train a selector only if the better choice varies reproducibly and the robot has observable evidence for that choice.

### Confirm on an uninterrupted sequence

Use the [existing three-skill cases](build_cases.py) after the paired pilot. Run the robot from reset to the end with no resets between skills. Change only the stopping controller. Each controller chooses its own switch times from observable inputs. The simulator scores the result after execution. Give every controller the same total control budget and count missed triggers, timeouts and failed first skills.

| Sequence | Required at handoff | Required after settling at the end |
|---|---|---|
| Lift a block, put it in the drawer, close the drawer | Correct block held, then released inside | Same block inside and drawer closed |
| Lift a block, put it in the drawer, toggle the LED | Same two conditions | Same block inside and requested LED state |

The grasp is temporary. The placement should persist. Check both milestones in order and require the final conditions together. Verify that the simulator can identify the specified block inside a closed drawer before scoring. Report the fraction of **all starts** that complete the sequence as the primary metric. Also report previous placements lost, switches before a valid handoff, elapsed controls and inference delay. A failed successor alone does not establish that the switch caused the failure. Use the matched branches above to test that explanation.
