# StayDone

**Will the robot do better if it stops now or keeps acting?**

Train one model across tasks to predict the consequences of ending a skill. For a standalone instruction, measure whether the goal survives a hold. For a sequence, measure whether the robot finishes the first skill and succeeds at the next one. The manipulation policies stay frozen.

**Next experiment · 25 December 2026.** Follow the [GPU handoff](#gpu-handoff) to compare current completion, success after holding and the effect of continuing on the same LIBERO camera histories. [Eleven synthetic checks passed on Linux](https://github.com/Ishneet0710/StayDone/actions/runs/51632028867). The raw archive, GPU inference and new robot outcomes still need verification. CALVIN tests whether the next instruction changes the decision.

## What we know

The [RSS 2027 Stage 1 submission](paper/StayDone_anonymous.pdf) studies retained success. In the [RoboEval comparison](paper/main.tex), the winning policy reached a goal that held for ten steps. Across those qualifying attempts, the goal remained satisfied 100 steps later in **98.7%** of held branches and **80.1%** of branches that continued acting from the same state. Neither branch ran a second skill.

Independent work also finds that policies can undo success. [Knowing When to Stop](https://arxiv.org/abs/2612.19947v2) predicts the outcome of a physical hold. [SparkVLA](https://arxiv.org/abs/2608.16172) ranks stopping against action prefixes. [ViSkill](https://arxiv.org/abs/2307.16503) uses the value of the next skill. Our open question is whether learning from **both outcomes of the same decision** improves retained or ordered success on unfamiliar tasks and policies.

On [500 LIBERO-10 rollouts](paper/main.tex), our current-state model scored 79.8% at 460 steps on average, the after-hold model 80.2% at 465, and a timer 81.4% at 468. The timer matched the realised test budget retrospectively. The 95% interval for the after-hold model minus that timer was −2.8 to +0.6 percentage points. We have demonstrated the failure mechanism in simulation. Transfer beyond a strong simple rule remains open.

## How we chose this question

We started by asking whether a camera could tell a robot when to stop. Three exploratory RoboEval results shaped the follow-up.

- **Try the simplest alternative early.** On [128 archived training starts](code/experiments/stop_or_continue/results/release_history_2026-12-14/opportunity.json), choosing between a timer and a guarded gripper release using the other 15 starts of each task scored 115/128. Even a perfect per-scene choice between those two rules could only match it. That left no room for a learned selector in that comparison. These starts cannot establish transfer or be compared directly with the submitted test scores.
- **Sample more than one event.** In the [same 128 starts](code/experiments/stop_or_continue/multistage_2026_12_15/evidence/decision_coverage.json), the earlier and later of a guarded release and 40% of the budget gave four wins for continuing, 23 for stopping and 101 ties. A [first model of the difference](code/experiments/stop_or_continue/multistage_2026_12_15/evidence/intervention.json) rescued three attempts and spoiled 17 on 64 development starts when each target task was omitted from fitting. It scored 42/64 against 56/64 for stopping early.
- **Look within the same task and time.** On 16 archived block stacks at step 80, three succeeded only if stopped there, three only if continued to step 120, five at either stop and five at neither. Each fixed choice scored 8/16. Perfect hindsight could reach 11/16. This motivates looking for observable differences across scenes. It does not establish that the differences are predictable.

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

## 1. Learn what continuing changes

At a decision point, compare two futures from the same history. **End now** applies the specified hold or starts the next skill. **Continue** executes the frozen policy until a specified later decision, then ends the skill. Record the same binary endpoint in both branches. Keep the intervention, duration and evaluation horizon explicit.

| End now | Continue | What the pair teaches |
|---|---|---|
| Success | Failure | Further action spoils the result |
| Failure | Success | Ending now is premature |
| Success | Success | Ending now saves time |
| Failure | Failure | Neither choice has earned a success declaration |

**Model.** Start with a frozen vision-language encoder for the instruction and camera history. Fit a shared four-class predictor on these pairs. The probability of success after ending now is the sum of the first and third rows. The expected gain from ending now is the first row's probability minus the second's. Keep ties in training and calibration. Test whether the four classes improve decisions over two separate outcome predictions and direct regression on the difference.

**Decision.** On calibration scenes, choose a minimum probability of retained success and the largest predicted loss worth accepting to save time. End early only when both criteria pass. Otherwise defer and check again. At the deadline, stop and measure the held outcome for every attempt, including timeouts. A timeout alone never signals success. Report false declarations separately from the decision to cease motion.

**First comparison.** The [collector](code/experiments/transfer_followup/pilot/collect.py) and [training summary](code/experiments/transfer_followup/results/hold_objective_2026-12-05/scaled_disagreements.json) describe 800 training rollouts across 20 LIBERO-Spatial and Object tasks with 100-step holds at steps 260, 390 and 520. Check raw files and prefix alignment on the cluster. Start with 260 versus 390 and 390 versus 520. Count both directions within each task and time, report hindsight headroom, and check how often timing alone explains the choice. Each rollout contributes two correlated pairs. Exclude event-selected frames from this comparison.

The collector saves extra images when the simulator predicate changes. [Earlier clip selection](code/experiments/transfer_followup/pilot/score.py) sampled evenly over saved images, so an extra frame could alter the input. Its effect on earlier results is unknown. For every model in this comparison, sample eight images from the same fixed clock through the decision point. Supply only images and instruction to the visual encoder. Exclude future executed commands, which may depend on later observations.

Use identical checkpoints and features for current-state, hold-only and paired models. Compare with a clock, gripper and motion cues, and calibrated reward scores. Start with the fixed two-stop comparisons. For repeated decisions, continuing at 260 gives another choice at 390. Fit the 390-versus-520 rule on other training resets and freeze it. Use the outcome at the stop it chooses as the continuation target at 260. Choosing the best stop in hindsight would leak future outcomes. Evaluate the complete rule from the start. The coarse grid checks implementation and coverage. Use denser policy boundaries for the main experiment.

**Transfer.** Split by reset before deriving pairs. Use LIBERO-Goal for calibration and treat the previously inspected LIBERO-10 results as development evidence. Reserve fresh starts, whole task families and a second policy for confirmation. Freeze thresholds before transfer. Report success at comparable execution time, paired rescues and harms, false approvals at matched acceptance of true successes, and uncertainty grouped by task and reset. Include the most effective simple rule fitted with the same access to target data.

**Training data.** Sample early, near completion and after apparent completion. Retain the natural mix on calibration and evaluation rollouts. Add normalised motion, gripper state and the proposed action prefix only when logged before execution. Test the gain from each input on identical starts. Use simulator state only for labels and replay checks. [RoboReward](https://arxiv.org/abs/2601.00675) and recorded RoboColosseum examples can supply auxiliary labels for visible completion and partial progress. A clipped video cannot tell us what would have happened if the robot had stopped.

**What to scale.** If one timing rule captures almost all available wins, change the sampled decisions before training a bigger model. Where both choices win in different scenes, hold the rollout budget fixed and compare more repeats against more task families and policies. Compare the frozen encoder with a fine-tuned adapter on those same pairs. Choose by held-out decision quality. A negative CALVIN result limits the handoff claim and leaves the standalone stopping test intact.

**Next round of supervision.** Keep the expensive search for informative decisions in simulation. On new training resets, run the frozen manipulation policy and record where the current stopping model disagrees with the strongest simple rule. Compare equal budgets of uniformly sampled forks against a mixture of half uniform and half disagreement forks. Match tasks, policy draws and total simulated controls. Include agreement cases so shared mistakes remain observable. Check replay, repeat uncertain outcomes with independent draws, then refit exactly the same model. Evaluate once on fresh, naturally distributed scenes. The test is whether selecting better examples reduces net failures per unit of simulation. Keep this separate from generating corrective robot actions.

## 2. CALVIN · does the next skill change the choice?

Use [X-VLA ABC→D](https://huggingface.co/2toINF/X-VLA-Calvin-ABC_D) and its [inference wrapper](code/experiments/stop_or_continue/calvin_handoff/xvla_local.py). The [catalog](code/experiments/stop_or_continue/calvin_handoff/development_cases.csv) describes symbolic tasks. The eight development starts use seeds 1701–1708 and stay separate from official evaluation chains.

The [eight starts and queue rules](code/experiments/stop_or_continue/calvin_handoff/pilot.py) are ready. The simulator driver and paired outcomes are pending. Start with reset 1701 and check both destinations from clean grasps.

1. Allow 160 controls to lift the selected block. At the first qualifying lift, save the full state, camera history, command-based proprioception and unissued actions. Count missed lifts as failed starts. Verify identical observations and controls on replay.
2. From that same grasp, request **stack the block** or **put it in the drawer**. For each destination, execute zero, half rounded up, or all of the remaining lift commands before querying the new skill. Reuse identical prefixes and match random draws by successor query. This gives at most 48 initial executions.
3. From each distinct prefix endpoint, separately hold for 30 controls and check whether the correct block remains grasped. This adds at most 24 holds shared across destinations. Start the next skill from the unheld snapshot. A stationary hold is a diagnostic and must never delay a successor branch.
4. Give every successor branch 160 controls from the common trigger, including the old commands. Require the correct block to be held at transfer. At first placement success, repeat the last pose and gripper command for 15 evaluation steps and check the same block again.
5. Report ordered success per start, rescues, harms, invalid transfers and execution time. A reversal requires at least one winning prefix for each destination and no winning prefix in common. Repeat each apparent reversal with four new draws. Check whether the choice changes even among prefixes that pass the hold. This pilot uses simulator triggers and cannot establish autonomous switching.

**Decision.** Compare immediate clearing, the original queue behavior, a single fixed rule, a rule per destination, and gripper or velocity cues. Check whether waiting for the same duration explains a gain. If one rule works, test it on fresh layouts. Train a selector only if the better choice varies reproducibly and the robot has observable evidence for that choice.

### Confirm on an uninterrupted sequence

Use the [existing three-skill cases](code/experiments/stop_or_continue/calvin_handoff/build_cases.py) after the paired pilot. Run the robot from reset to the end with no resets between skills. Change only the stopping controller. Each controller chooses its own switch times from observable inputs. The simulator scores the result after execution. Give every controller the same total control budget and count missed triggers, timeouts and failed first skills.

| Sequence | Required at handoff | Required after settling at the end |
|---|---|---|
| Lift a block, put it in the drawer, close the drawer | Correct block held, then released inside | Same block inside and drawer closed |
| Lift a block, put it in the drawer, toggle the LED | Same two conditions | Same block inside and requested LED state |

The grasp is temporary. The placement should persist. Check both milestones in order and require the final conditions together. Verify that the simulator can identify the specified block inside a closed drawer before scoring. Report the fraction of **all starts** that complete the sequence as the primary metric. Also report previous placements lost, switches before a valid handoff, elapsed controls and inference delay. A failed successor alone does not establish that the switch caused the failure. Use the matched branches above to test that explanation.

## 3. ToyBlocks · test a learned boundary

Use [ManiFlow](https://huggingface.co/allenai/maniflow-tb) with the [pinned ToyBlocks source](https://github.com/allenai/ToyBlocks/commit/84838aa6a95dc470d035a3164c3811cd25e861cb). The [H200 software check](code/experiments/stop_or_continue/handoff/checks/120807.txt) and [broker check](code/experiments/stop_or_continue/handoff/checks/120840.txt) used synthetic inputs. The simulator, assets, checkpoint and replay adapter still need integration.

Start with a fixed pick-and-place plan. Verify which instruction is active, since the planner can advance before the low-level controller ends. Find the first DONE marker in the executable part of the queue. Branch before the last **r** uncommitted controls, up to five. Preserve committed actions and the gripper target.

| [Decision](code/experiments/stop_or_continue/handoff/options.py) | Before the next skill | What the comparison measures |
|---|---|---|
| Switch now | Clear the remaining queue | Immediate handoff |
| Wait | Hold for r controls | Time to settle |
| Finish | Execute r controls | Effect of moving versus waiting equally long |
| Scheduled | Finish and wait for the ordinary query | Extra scheduler delay |

Use 32 independent development layouts, two named target supports and four matched policy draws. Allow 150 controls to find the marker and 150 from the fork, then hold for 15 evaluation controls. Count missing triggers. Keep the unmodified planner and a separate 30-control hold as controls. Confirm replay before scoring. Use independent draws to select and evaluate choices, then confirm on fresh layouts.

### Learning to transfer between skills

The [draft model](code/experiments/stop_or_continue/handoff/model.py) estimates the probability of a valid transfer multiplied by the probability of successful placement given a valid transfer. Compare it with predicting the gain over the scheduled behavior directly. Keep inputs and training branches identical.

Use camera history, robot state, queued commands and the next instruction when available. Keep simulator state and future observations out of the deployed rule. Compare with hold-only supervision and versions without the next instruction or action content. Keep all branches from a reset in one split. Freeze thresholds before testing on unseen layouts and a second policy, [DB-CogACT](https://huggingface.co/Dexmal/calvin-db-cogact). Simulated YAM is an optional retention check. Physical trials are outside the current plan.

## GPU handoff

Keep this README as the single current plan. At each verified milestone, update the evidence and next experiment, then commit the related code, checks and documentation together. Record negative results as well as improvements.

Use an allocated Linux GPU machine with Git, Linux graphics libraries for EGL, NVIDIA drivers and `uv`. On NSCC, run computation through PBS, including preprocessing. The [status script](code/experiments/stop_or_continue/nscc_status.sh) only checks an existing authenticated SSH session. On other clusters use their scheduler. No physical robot, specific cluster account or home directory is required.

### 1. Check a fresh checkout

Run from the repository root. The default work area is ignored by Git. Set `STAYDONE_WORK` to a dedicated absolute scratch path if needed. The [manual GitHub check](.github/workflows/paired-checks.yml) uses synthetic examples and needs no simulator or weights.

```sh
export STAYDONE_WORK="${STAYDONE_WORK:-$PWD/inputs/paired}"
export TF_DIR="$PWD/code/experiments/transfer_followup"
uv venv --python 3.12 "$STAYDONE_WORK/analysis"
export ANALYSIS="$STAYDONE_WORK/analysis/bin/python"
uv pip install --python "$ANALYSIS" -r "$TF_DIR/requirements-pairs.txt"
"$ANALYSIS" -m unittest discover -s "$TF_DIR/pilot"
"$ANALYSIS" -m unittest discover -s code/experiments/stop_or_continue/calvin_handoff
```

### 2. Locate training data or regenerate it

**The clone contains no raw LIBERO rollouts or model weights.** If you have the original 800 training files, set `LIBERO_TRAIN` to their directory and skip collection. Use one copy per reset, named like `libero_object_00_000.npz`. The reader checks 40 resets per task across 20 tasks. Use the raw collector or replay files containing JPEGs, timestamps, task metadata, the success trace and all three 100-step holds. Cached features and summary JSONs alone cannot reconstruct these pairs.

Otherwise generate a **new training set**. The [setup script](code/experiments/transfer_followup/pilot/setup_full.sh) installs the pinned [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero) server and its separate LIBERO client. Setup and the first policy launch need access to upstream packages and weights. Use an isolated compute node. Keep the server in a second shell on the same node and stop it before scoring.

```sh
# Server shell, from the repository root with the same STAYDONE_WORK
export STAYDONE_WORK="${STAYDONE_WORK:-$PWD/inputs/paired}"
bash code/experiments/transfer_followup/pilot/setup_full.sh collect
cd "$STAYDONE_WORK/openpi"
.venv/bin/python scripts/serve_policy.py --env LIBERO
```

```sh
# Original shell, after the policy is listening on port 8000
export LIBERO_CONFIG_PATH="$STAYDONE_WORK/libero-config"
export LIBERO_TRAIN="$STAYDONE_WORK/raw-train"
export MUJOCO_GL=egl
PYTHONPATH="$STAYDONE_WORK/openpi/examples/libero" "$STAYDONE_WORK/libero-client/bin/python" \
  "$TF_DIR/pilot/collect.py" --output "$STAYDONE_WORK/smoke" --splits train \
  --trials 1 --hold --train-holds --preflight
```

Check for three completed rollouts and no restore errors. Then use a separate training directory. Do not merge the smoke data into training.

```sh
PYTHONPATH="$STAYDONE_WORK/openpi/examples/libero" "$STAYDONE_WORK/libero-client/bin/python" \
  "$TF_DIR/pilot/collect.py" --output "$LIBERO_TRAIN" --splits train \
  --trials 40 --hold --train-holds
```

### 3. Check decision coverage before GPU scoring

Use a new output directory. Add further non-overlapping input directories after `--input` if the archive is sharded.

```sh
export PAIR_OUTPUT="$STAYDONE_WORK/pairs-v1"
"$ANALYSIS" "$TF_DIR/pilot/paired_stops.py" \
  --input "${LIBERO_TRAIN:?Set the training directory}" --output "$PAIR_OUTPUT" --export-clips
```

Inspect `coverage.json`. The expected 1,600 comparisons come from 800 resets. `extra_over_task_and_time` counts the additional correct decisions perfect foresight could make over the best fixed choice in each task and time. If it is zero, there is no room to improve that reference on this grid. Check denser boundaries before spending GPU time. `labels.json` holds the outcomes separately from the camera inputs. Archive checks alone cannot verify physics replay.

### 4. Score one reset, then the full set

The [frozen scorer](code/experiments/transfer_followup/scripts/score_robometer_clips.py) uses [Robometer](https://github.com/robometer/robometer/tree/352d160389daa964788de1ec933d1925f3a6de4f) on CUDA. Use a fresh score directory for a changed checkpoint or dataset. A second invocation resumes by filename.

```sh
bash "$TF_DIR/pilot/setup_full.sh" score
export RBM="$STAYDONE_WORK/robometer/.venv/bin/python"
"$RBM" -c 'import torch; print(torch.cuda.get_device_name(0))'
"$RBM" "$TF_DIR/scripts/score_robometer_clips.py" --input "$PAIR_OUTPUT/clips" \
  --output "$PAIR_OUTPUT/scores" --checkpoint "$STAYDONE_WORK/robometer-native" --limit 1
```

Confirm two fixed stops were scored. The remaining commands finish extraction and fit the [first comparison](code/experiments/transfer_followup/pilot/compare_pairs.py).

```sh
"$RBM" "$TF_DIR/scripts/score_robometer_clips.py" --input "$PAIR_OUTPUT/clips" \
  --output "$PAIR_OUTPUT/scores" --checkpoint "$STAYDONE_WORK/robometer-native"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$ANALYSIS" "$TF_DIR/pilot/compare_pairs.py" \
  --paired "$PAIR_OUTPUT" --scores "$PAIR_OUTPUT/scores" --output "$PAIR_OUTPUT/comparison.json"
```

Read each time pair separately. Every task is scored by a model fitted without that task. The first diagnostic uses fixed 0.5 probability thresholds and zero gain margins. `expected_random_successes` matches a method's observed early-stop frequency within each task and time without selecting scenes by outcome. Report rescues, harms and mean step. This diagnostic uses training tasks and two decisions at a time. Repeated decisions, frozen calibration, cross-policy transfer and no-reset chains require separate experiments.

### Other checks and archives

With PyTorch and NumPy installed, these commands check the handoff code and list the CALVIN starts.

```sh
python code/experiments/stop_or_continue/calvin_handoff/pilot.py
python -m unittest discover -s code/experiments/stop_or_continue/handoff -p 'test_handoff.py'
```

- [ToyBlocks analysis](code/experiments/stop_or_continue/handoff/panel.py) expects one JSON record per reset with four draws, two goals and four decisions in the table's order. [Training](code/experiments/stop_or_continue/handoff/fit.py) requires separate training and development caches. Neither accepts the CALVIN pilot as a substitute.
- [Submitted manuscript](paper/main.tex) · [Appendix](paper/appendix.tex) · [Figure sources](paper/figures/src/) · [Figure composition](paper/figures/ai_layout/). Build with `cd paper && latexmk -pdf main.tex`. Keep `fig1_v3.png` as the input to [the final figure script](paper/figures/ai_layout/branch1v4.py).
- [Verifier results](code/verifier/results/) · [RoboEval protocol](code/roboeval/LOCKED_PROTOCOL.json) · [Rollouts](code/rollouts/) · [Prior comparisons](code/experiments/stop_or_continue/results/). The two historical study directories contain frozen text inputs for PBS checksums. Stage those with their scripts. The [cache checksums](code/experiments/stop_or_continue/multistage_2026_12_15/local_inputs.sha256) identify external numerical inputs.
