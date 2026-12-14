# StayDone transfer experiments

The December 5 follow-up is complete. See the [results and replay instructions](../code/experiments/transfer_followup/results/hold_objective_2026-12-05/README.md) for the dense stopping sweep, LoRA, and RoboCasa experiments. The original experiment plan appears below.

The NSCC follow-up includes 20 YAM test rollouts with 220 verified checkpoint replays, a 12-house MolmoSpaces placement pilot, and a YAM threshold diagnostic using six separate development seeds. The completed RoboEval ablation compares the two training sets on 80 test scenes across eight task families. The undo-negative arm reached 93.33% after-hold success, and the matched pre-success arm reached 93.75%. The paired 95% interval for the difference was −3.54 to +2.71 percentage points. [Simulation results and diagnostics](../code/experiments/transfer_followup/results/nscc_sim_2026-12-10/README.md)

Start with the **current-state versus 100-step hold objective**. Use the same checkpoints and inputs for both heads, and compare how many goals survive at the same stopping budget. The existing data shows why this is the next experiment. The mixed continued head ranked ManiSkill deadline states better than the LIBERO-only head, but it barely stopped before the LIBERO deadline.

## What the completed runs show

| Evaluation | Result |
| --- | --- |
| Held-out LIBERO-10, 200 rollouts | From 20 to 380 continued labels per class, deadline task-macro AUROC rises from 0.56 to 0.79. Paired 95% interval for the gain is 0.09 to 0.39, across the eight tasks with both labels. Balanced accuracy at the locked threshold is 0.52. |
| LIBERO to RoboEval, 48 rollouts in four families | At step 80 the LIBERO-only continued head gives 0.48 pooled AUROC and frozen Robometer gives 0.67. |
| LIBERO plus RoboEval to ManiSkill, 60 rollouts in five tasks | Deadline macro AUROC is 0.72 for mixed continued, 0.70 for mixed cut, 0.69 for frozen Robometer and 0.51 for LIBERO-only continued. Mixed continued minus LIBERO-only continued is 0.21 (paired 95% interval 0.11 to 0.31). Intervals against mixed cut and frozen Robometer include zero. |
| Mixed continued stopping on 200 saved LIBERO-10 rollouts | 79.0% after the hold at 512.9 steps, compared with 79.0% at 520 for the timer. At identical offline stop counts (442 mean steps), mixed continued gives 78.5%, mixed cut 80.5% and frozen Robometer 76.5%. |

The ManiSkill transfer holds out all evaluation rollouts and tasks from head training and calibration. The published Robometer backbone used other ManiSkill trajectories through FAILSafe. In the constructed undo probe, mixed continued ranks 38/45 pairs correctly. At the locked threshold it accepts 14/45 displaced goals and rejects 13/45 preserved goals. In 60 natural trajectories it rejects all 19 early positives. The paper's original StayDone verifier uses DINOv2 and has a separate protocol, including TOPReward and Robometer as same-stop judges. The original LIBERO-Plus paired interval needs the per-instance NAS outputs.

## Reproduce on CPU

Run from the root of the ZIP or repository. The ZIP includes 680 LIBERO, 120 RoboEval and 60 ManiSkill feature files, the locked head coefficients, and the original result JSONs. The GitHub branch contains the scripts and this guide. Use Python 3.12 and the pinned analysis dependencies. Allow a few minutes to refit the larger sweeps.

```bash
cd code/experiments/transfer_followup
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p replay
python pilot/evaluate.py --input followup/features --output replay/libero.json > replay/libero.log
python followup/analyze_transfer.py results/StayDone_Heldout_Generalization_Results.json
python followup/analyze_label_scaling.py > replay/scaling.log
python followup/analyze_multisource.py replay/multisource.json
python followup/analyze_roboeval.py followup/roboeval-completed/features results/StayDone_Heldout_Generalization_Results.json replay/roboeval.json
python followup/analyze_maniskill.py followup/maniskill_locked_heads.npz --features followup/maniskill-completed/features --output replay/maniskill.json
python followup/analyze_mixed_stopping.py replay/mixed_stopping.json > replay/mixed_stopping.log
```

The three replay commands for RoboEval, ManiSkill and mixed stopping have been checked against the published JSON byte for byte. The label scaling script writes `StayDone_Label_Count_Scaling.json` one directory above `followup/`. The transfer script writes `followup/StayDone_Transfer_Followup.json`. Reference JSONs in `results/` are separate. The archived GPU collectors and scoring scripts preserve the software revisions and simulator settings. Their `/workspace` paths and policy/checkpoint setup are from the original jobs.

## Original experiment plan

### 1. Train on the hold outcome

**Question.** Does a label for “the goal still holds 100 control steps after stopping” improve actual stopping relative to a label for “the goal holds now”?

Use the RGB history **up to** each checkpoint and the instruction as the input. Fork the simulator at the checkpoint, freeze arm motion and keep the final gripper target for 100 control steps. Store the current predicate, the final predicate after the hold, and the full hold trace. Keep early failures and any recoveries. Preserve rollout IDs, task instructions, seed, policy checkpoint, clip timestamps, controls, and simulator revision so every method can use the same rollouts. Audit snapshot restoration by replaying the next original action and checking the resulting state. The original LIBERO training split lacks these hold labels and needs to be collected again.

Start with LIBERO. With the original OpenPI policy server and LIBERO collection environment installed, use two new output directories. The training flags add holds at steps 260, 390, and 520 on every split. Verify the restoration on a small pilot before running the full collection. Robometer extraction uses the separate Robometer CUDA environment from the archived setup, and the final CPU command uses the analysis environment above.

```bash
# With the OpenPI websocket server listening on the original port
python pilot/collect.py --output hold_smoke --trials 2 --hold --preflight
python pilot/collect.py --output hold_raw --trials 20 --hold --train-holds

# In the Robometer CUDA environment
python pilot/score.py --input hold_raw --output hold_features --hold-checkpoints

# In the CPU analysis environment
python followup/compare_hold_objective.py hold_features hold_objective_results.json
```

The head comparison normalizes frozen features and fits two logistic heads at the same checkpoints. It tunes the stopping threshold on disjoint source calibration tasks to the nearest attainable mean deadline fraction, defaults to 0.85, and checks a frozen Robometer score the same way. It reports actual stop steps, post-hold success, early misses, and paired task-cluster intervals. The per-checkpoint records are JSON in the scalar `rows` field of each `.npz`, aligned with the `features` matrix. Each row needs `suite`, `task_id`, `attempt`, `split`, `step`, `y`, `hold_success` (keyed by string step number), and the frozen `baseline` success score. Steps must be comparable control ticks within each benchmark.

For the decision run, add TOPReward on those same RGB prefixes, a fixed deadline timer, and a score-free timer at the same mean stop. Compare checkpoints at 50%, 75% and 100% of each task's deadline, or record and freeze an equivalent schedule before scoring. Lock thresholds and a rule for reporting the speed–success curve using source calibration only. Report a paired task-cluster 95% interval for differences, and keep natural outcomes separate from controlled displacements. The CPU smoke checks the new objective code and schema. The new flag paths, second-source hold collection, and TOPReward adapter need a simulator/GPU run.

### 2. Test transfer to a new benchmark, then update the backbone

Use LIBERO and RoboEval source rollouts with verified hold labels. Reserve a task split from both sources for tuning. For a first target, use 12 RoboCasa365 atomic tasks and 25 predeclared seeds per task (300 rollouts), with a single released policy such as the benchmark's pi0.5. Pin the simulator, task list, camera and checkpoint. Keep all RoboCasa365 target labels out of training, validation, and threshold selection. Verify the exact task identities, available policy checkpoints and Robometer training overlaps before locking the split. Describe exposure separately for the backbone and the new head. Start with a few rollouts and verify that the simulator supplies both label outcomes and that the hold action reproduces the intended stationary control on this robot. [RoboCasa365 benchmark and policy families](https://robocasa.ai/leaderboard) · [Robometer training data](https://arxiv.org/html/2603.02115v1)

Once the matched head run works, fine-tune the same Robometer-4B checkpoint with LoRA on each label objective. Use the **same raw RGB prefixes, instructions, sample order, number of updates and splits**. Run roughly 1,000 then 5,000 distinct clips if the data supports it, with nested datasets and balanced source task coverage. Start with a 100-update memory and throughput check on one 48 GB GPU before scheduling parallel arms. Compare the frozen-feature heads, the two LoRA arms, frozen Robometer and TOPReward with the same stopping protocol. The primary endpoint is 100-step hold success at comparable actual stop budgets on the sealed target; also report early false accepts, false rejects, and task-cluster intervals. Save the data manifest, adapter checkpoints, per-rollout predictions and cost.

The ZIP includes the frozen-head comparison, the previous collection/scoring code, feature caches and saved results. Fresh source hold labels, raw RGB clips, the RoboCasa365 rollout adapter and the LoRA trainer are needed for the full transfer run. A gain on a sealed target would establish cross-benchmark transfer for these sources and checkpoints. Universal coverage remains an open question.
