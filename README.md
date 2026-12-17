# StayDone

**When should a robot stop moving, and when is it ready for the next skill?**

A grasp can be stable enough to hold. Is it also a good starting point for stacking a block or placing it in a drawer? We will change the last few movements of the lift, keep both policies frozen, and measure whether the next skill succeeds.

**Next experiment · 17 December 2026.** Connect frozen X-VLA to CALVIN on NSCC. Start with reset 1701, verify the lift can be replayed exactly, and check both destinations from clean grasps. The [eight starts and queue rules](code/experiments/stop_or_continue/calvin_handoff/pilot.py) are ready. The simulator driver and paired successor outcomes are still pending.

## What we know

The [RSS 2027 Stage 1 submission](paper/StayDone_anonymous.pdf) studies retained success. In the [RoboEval comparison](paper/main.tex), the winning policy reached a goal that held for ten steps. Across those qualifying attempts, the goal remained satisfied 100 steps later in **98.7%** of held branches and **80.1%** of branches that continued acting from the same state. Neither branch ran a second skill.

The follow-up asks whether training on the **outcome of the next skill** improves handoffs beyond predicting stable completion. [Knowing When to Stop](https://arxiv.org/abs/2612.19947) motivates a hold-only predictor, [SparkVLA](https://arxiv.org/abs/2608.16172) motivates comparing action prefixes, and [ViSkill](https://arxiv.org/abs/2307.16503) motivates scoring downstream success. Use these as comparisons. A simple rule that survives transfer is a useful finding.

## How we chose this question

We started by asking whether a camera could tell a robot when to stop. Two exploratory RoboEval results changed what we wanted to learn.

- **Try the simplest alternative early.** On [128 archived training starts](code/experiments/stop_or_continue/results/release_history_2026-12-14/opportunity.json), choosing between a timer and a guarded gripper release using the other 15 starts of each task scored 115/128. Even a perfect per-scene choice between those two rules could only match it. That left no room for a learned selector in that comparison. These starts cannot establish transfer or be compared directly with the submitted test scores.
- **Check what the data can teach.** In a [separate timing comparison on the same starts](code/experiments/stop_or_continue/multistage_2026_12_15/evidence/decision_coverage.json), we compared the earlier and later of a guarded release and 40% of the task budget. Only four cases favored continuing and 23 favored stopping. The other 101 were ties. Before scaling a model, check that training covers both outcomes. Running the next skill also gives us an outcome a stationary hold cannot reveal.

## How we judge a contribution

**What would a reader do differently after seeing our results?** We chose this standard for StayDone by comparing papers coauthored by Jiafei Duan with closely related work. The lessons below are our interpretation.

| Example | What the comparison taught us |
|---|---|
| [VLS](https://arxiv.org/abs/2602.03973) and [DynaGuide](https://arxiv.org/abs/2506.13922) | Both steer policies during inference. VLS asks whether a vision-language model can generate differentiable rewards for unfamiliar spatial and language conditions. A familiar problem can support a specific new mechanism. |
| [BiCAT](https://arxiv.org/html/2611.23499v1) and [M²Tok](https://arxiv.org/abs/2609.18259) | BiCAT lets each arm's encoding use information from its partner. Its gain over the best baseline per group grew from 1.5 points on single-arm tasks to 21.3 on tightly coupled tasks. Predict where a method should help least as well as most. |
| [VLALagBench](https://arxiv.org/html/2611.03103v1) and [ReflexBench](https://arxiv.org/html/2608.14379v1) | Frequency and execution mode had already been studied. Separating stale observations from robot pauses helped VLALagBench predict which settings to deploy. For StayDone, separate the effects of moving, waiting and clearing queued actions. |

### When to keep going, change direction or finish

1. **Keep the question stable.** A close paper usually gives us a baseline. Reopen the question if comparable evidence already answers it or our results undermine the mechanism. Stop reading broadly once we can name the closest method, the cheapest alternative and the experiment that distinguishes them.
2. **Test one prediction.** If the destination matters, changing only the requested destination should sometimes reverse the preferred action on the same grasp. If a rule per destination explains the result, drop the claim that we need scene-specific learning. If clearing the queue wins, test how reliably that fix transfers.
3. **Match the paper to the evidence.** Aim for one useful decision, a fair comparison, an explanation of where it works and fails, and confirmation on fresh scenes. Add a second policy for a cross-policy claim and hardware for a physical deployment claim. A new architecture, scaling laws and a long benchmark list are optional.

## 1. CALVIN · test the decision before training

Use [X-VLA ABC→D](https://huggingface.co/2toINF/X-VLA-Calvin-ABC_D) and its [inference wrapper](code/experiments/stop_or_continue/calvin_handoff/xvla_local.py). The [catalog](code/experiments/stop_or_continue/calvin_handoff/development_cases.csv) describes symbolic tasks. The eight development starts use seeds 1701–1708 and stay separate from official evaluation chains.

1. Allow 160 controls to lift the selected block. At the first qualifying lift, save the full state, camera history, command-based proprioception and unissued actions. Count missed lifts as failed starts. Verify identical observations and controls on replay.
2. From that same grasp, request **stack the block** or **put it in the drawer**. For each destination, execute zero, half rounded up, or all of the remaining lift commands before querying the new skill. Reuse identical prefixes and match random draws by successor query. This gives at most 48 initial executions.
3. Give every branch 160 controls from the common trigger, including the old commands. Require the correct block to be held at transfer. At first placement success, repeat the last pose and gripper command for 15 evaluation steps and check the same block again.
4. Report ordered success per start, rescues, harms, invalid transfers and execution time. A reversal requires at least one winning prefix for each destination and no winning prefix in common. Repeat each apparent reversal with four new draws. This pilot uses simulator triggers and cannot establish autonomous switching.

**Decision.** Compare immediate clearing, the original queue behavior, a single fixed rule, a rule per destination, and gripper or velocity cues. Check whether waiting for the same duration explains a gain. If one rule works, test it on fresh layouts. Train a selector only if the better choice varies reproducibly and the robot has observable evidence for that choice.

## 2. ToyBlocks · test a learned boundary

Use [ManiFlow](https://huggingface.co/allenai/maniflow-tb) with the [pinned ToyBlocks source](https://github.com/allenai/ToyBlocks/commit/84838aa6a95dc470d035a3164c3811cd25e861cb). The [H200 software check](code/experiments/stop_or_continue/handoff/checks/120807.txt) and [broker check](code/experiments/stop_or_continue/handoff/checks/120840.txt) used synthetic inputs. The simulator, assets, checkpoint and replay adapter still need integration.

Start with a fixed pick-and-place plan. Verify which instruction is active, since the planner can advance before the low-level controller ends. Find the first DONE marker in the executable part of the queue. Branch before the last **r** uncommitted controls, up to five. Preserve committed actions and the gripper target.

| [Decision](code/experiments/stop_or_continue/handoff/options.py) | Before the next skill | What the comparison measures |
|---|---|---|
| Switch now | Clear the remaining queue | Immediate handoff |
| Wait | Hold for r controls | Time to settle |
| Finish | Execute r controls | Effect of moving versus waiting equally long |
| Scheduled | Finish and wait for the ordinary query | Extra scheduler delay |

Use 32 independent development layouts, two named target supports and four matched policy draws. Allow 150 controls to find the marker and 150 from the fork, then hold for 15 evaluation controls. Count missing triggers. Keep the unmodified planner and a separate 30-control hold as controls. Confirm replay before scoring. Use independent draws to select and evaluate choices, then confirm on fresh layouts.

## 3. Learning and transfer

The [draft model](code/experiments/stop_or_continue/handoff/model.py) estimates the probability of a valid transfer multiplied by the probability of successful placement given a valid transfer. Compare it with predicting the gain over the scheduled behavior directly. Keep inputs and training branches identical.

Use camera history, robot state, queued commands and the next instruction when available. Keep simulator state and future observations out of the deployed rule. Compare with hold-only supervision and versions without the next instruction or action content. Keep all branches from a reset in one split. Freeze thresholds before testing on unseen layouts and a second policy, [DB-CogACT](https://huggingface.co/Dexmal/calvin-db-cogact). Simulated YAM is an optional retention check. Physical trials are outside the current plan.

## NSCC and reproduction

Keep this README as the single current plan. At each verified milestone, update the evidence and next experiment, then commit the related code, checks and documentation together. Record negative results as well as improvements.

Run experiments through PBS on NSCC. Keep credentials, simulator assets, checkpoints and raw runs outside Git. The [status script](code/experiments/stop_or_continue/nscc_status.sh) checks an existing authenticated SSH session. Verify the current allocation before submitting jobs. No hardware connection is needed.

From the repository root on an allocated node, these commands check software and list the proposed starts. They produce no robot outcomes.

```sh
python -m unittest discover -s code/experiments/stop_or_continue/calvin_handoff -p 'test_pilot.py'
python code/experiments/stop_or_continue/calvin_handoff/pilot.py
python -m unittest discover -s code/experiments/stop_or_continue/handoff -p 'test_handoff.py'
```

- [ToyBlocks analysis](code/experiments/stop_or_continue/handoff/panel.py) expects one JSON record per reset with four draws, two goals and four decisions in the table's order. [Training](code/experiments/stop_or_continue/handoff/fit.py) requires separate training and development caches. Neither accepts the CALVIN pilot as a substitute.
- [Submitted manuscript](paper/main.tex) · [Appendix](paper/appendix.tex) · [Figure sources](paper/figures/src/) · [Figure composition](paper/figures/ai_layout/). Build with `cd paper && latexmk -pdf main.tex`. Keep `fig1_v3.png` as the input to [the final figure script](paper/figures/ai_layout/branch1v4.py).
- [Verifier results](code/verifier/results/) · [RoboEval protocol](code/roboeval/LOCKED_PROTOCOL.json) · [Rollouts](code/rollouts/) · [Prior comparisons](code/experiments/stop_or_continue/results/). The two historical study directories contain frozen text inputs for PBS checksums. Stage those with their scripts. The [cache checksums](code/experiments/stop_or_continue/multistage_2026_12_15/local_inputs.sha256) identify external numerical inputs.
