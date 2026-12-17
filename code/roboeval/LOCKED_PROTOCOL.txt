# StayDone on RoboEval: locked protocol (25 Nov 2026, ~02:20 UTC)

This file and `LOCKED_PROTOCOL.json` are locked before the analysis uses any test outcome. Their sha256 and the lock time are in `/mnt/nas/ishneet/qplan/VERIFIER_RESULTS.md`. The pipeline mirrors LIBERO-Plus (`verifier/crossfit2.py`, `grid.py`, `top_rows.py`, `crossfit_alt.acc_thr`). Every deviation from LIBERO-Plus is listed in section 9.

**What had been seen before the lock.** The π0.5 collection agent had computed log-based descriptive statistics on the π0.5 test split: first success by N and loss kinds (`roboeval/STATUS.md`, 01:50 UTC). It had also extracted test features and labels. The analysis agent writing this protocol has not looked at any of those numbers. On test, no controller, threshold, timer, judge score or verifier output has been computed. Rho test outcomes have not been inspected.

## 1. Policies, protocols, splits
| | π0.5 (challenge winner) | Rho |
|---|---|---|
| RoboEval commit | c8b7959 (challenge) | 7199e5c (Rho-pinned) |
| variation | PositionAndOrientation | Position+Orientation |
| official budget N per attempt (steps, 20 Hz) | LiftPot 200, LiftTray 200, StackTwoBlocks 400, StackSingleBookShelf 800, CubeHandover 400, PackBox 400, PickSingleBookFromTable 300, RotateValve 400 | 250 for every task |
| data horizon (continued rollouts) | 1.5N; time input clamped at N (CLAMP=1) | 1.5N; no time input |
| train / val seeds | 3000000+ (100/task) / 3010000+ (25/task) | 5000000+ (100/task) / 5010000+ (25/task) |
| test | 3020000+, 50 instances/task x 3 attempts | 5020000+, 50 instances/task x 3 attempts |
| freeze (scoring) | 100 steps: zero end-effector delta, grippers at last command | 100 steps: last commanded absolute ee targets and gripper commands repeated |

Seeds are start + task_index*100000 + i.

**Training pool.** The training pool is train ∪ val: 125 rollouts per task and 1,000 per policy, one attempt each. The test set is used only for the final tables.

Each table compares controllers on one frozen policy under that policy's released protocol. Absolute scores and the differences between the two tables do not isolate policy effects.

## 2. Stopping and scoring
- **Primary table.** Every controller stops by N per attempt. Checks come every 10 steps, t = 10, 20, ..., N. Data up to 1.5N is used only for training labels. This mirrors LIBERO-Plus, where stops came by 520 and the data ran to 700.
- **Persistent success (primary).** Replay the logged actions of the attempt open-loop from the identical reset up to the stop step S, apply the policy's 100-step freeze, and read the success predicate at the end of the freeze. The replay uses a fresh env per replay where the collection glue does so (Rho).
- **Also reported:** the predicate right after step S, and whether it holds at every freeze step.
- **Replay check.** Every replay's prefix trace is compared with the logged trace. The mismatch count is reported. The outcome is taken from the replay.
- **env.fail and unhealthy.** If an attempt's logged episode ended with env.fail or unhealthy at step L, and L is at or before a controller's stop, that attempt is a failure for that controller.
  - It counts as the kept, final attempt; no retry follows.
  - The controller is charged the policy steps it would have used: the timer T, N for Base and for the StayDone fallback, or its own stop if that falls after L.
  - A stop rule sees checks only up to L. If it fires before L, the attempt is a normal stop.
- **Controllers never see** fail, unhealthy, the predicate, the clauses, future frames, or other attempts' outcomes.
- **Step accounting.** Policy steps are summed over the attempts used. Freeze steps (100 per scored attempt) and resets (attempts − 1) are reported separately.

## 3. Rows (per policy, the same 400 test instances, each over 6 attempt orders)
1. **Official first success by N (reference).** Success at some step ≤ N, before any env.fail or unhealthy. One attempt, averaged over the 3 attempts. This is not a persistent-success number.
2. **Base.** One attempt run to N, then the freeze. Averaged over the 3 attempts.
3. **Per-task timer alone.** Stop at T_task, freeze, keep the first attempt.
4. **Timer + TOPReward-32B.** Stop at T_task. Accept if the score is above the threshold, otherwise reset and retry. The third attempt is forced.
5. **Timer + Robometer-4B.** Same as row 4.
6. **Timer + cut verifier.** Trained on recordings cut at first success, including the exact first-success frame.
7. **Timer + continued verifier.** The StayDone verifier.
8. **StayDone stop, one attempt.** Learned stop rule with fallback N, no accept decision, first attempt.
9. **Full StayDone.** Learned stop + continued-verifier accept, up to 3 attempts.
10. **Oracle ceiling.**
    - The oracle stop s* is the first step at which the predicate has held for 10 consecutive steps. If there is none by N, the stop is N.
    - Both versions apply the same freeze.
    - 10a, one attempt: the first attempt.
    - 10b, up to 3 attempts: keep the first attempt in the order whose s* ≤ N; otherwise the third attempt, stopped at N.

## 4. Verifiers (hyperparameters carried over unchanged from LIBERO-Plus)
- **Features.** Frozen DINOv2-B/14 (facebook/dinov2-base). Per camera: 224x224 bilinear, CLS + 4x4 average-pooled patch tokens. Cameras: head, left_wrist, right_wrist, giving 51 x 768 tokens. Features come from the collection agents' extractors (`glue/extract_feats_re.py`, `rho/glue/extract_feats_rho.py`).
- **Head.** As `verifier/train_head.Head`: LayerNorm → linear 768→256 + learned token positions; attention pooling with a task-ID query (8 tasks); task bias; MLP; BCE.
- **Training.** AdamW lr 3e-4, weight decay 0.05, OneCycle, batch 256, 30 epochs, seed 0.
- **Folds.** 5 instance folds per policy: within each task, rollouts sorted by seed, fold = rank mod 5.
- **Scores.** The OOF score is the logit from the head trained without that rollout's fold. The deployed test score is the mean of the 5 fold heads' logits.
- **Continued labels.** Every stored check frame t (10, 20, ... up to the end of the rollout, at most 1.5N) is labelled by the predicate after step t.
- **Cut labels** (LIBERO "truncated" recipe; rng seeded per rollout):
  - Rollouts with a first success s: up to 8 negatives from the check frames before s (the 2 latest plus 6 random), and one positive, the exact first-success frame (the observation after step s).
  - Rollouts that never succeed: 8 negatives, the last check frame plus 7 random check frames.
  - When s is not a multiple of 10, the s frame is rendered by replaying to s in a fresh env with the collection cameras and resolution, then encoded identically. On a sample, the rendered check frames are verified to match the stored ones.
- **Cut and continued** use the same training rollouts, encoder, views, head, folds and fitting rule.

## 5. Fitting (training pool only; one rule for all rows)
- **Per-task timer T_task.**
  - Candidates: T in {10, 20, ..., N}.
  - Objective: mean over the task's 125 training rollouts of persistent success at T, obtained by replaying to T and applying the freeze.
  - For fitting, a rollout counts as a success only if the predicate holds at T and at the end of the freeze. With this definition the predicate at T is an exact upper bound, so ticks can be pruned and the result is the exact optimum.
  - Rollouts with env.fail or unhealthy at or before T count 0. Ties go to the larger T (the LIBERO rule).
- **StayDone stop rule** (crossfit2):
  - Stop at the first run of k in {1, 2, 3, 4} consecutive OOF logits above thr. Checks are t = 10, ..., N − 10; with no stop, the attempt stops at N.
  - thr grid: −6 to 12 in steps of 0.25, plus never-stop.
  - Objective: Δ = mean over training rollouts of [predicate at the stop − predicate at N], from the logged trace, with the fail rule of section 2.
  - Selection maximises the 5-point moving average of Δ along thr. Ties go to the larger k, then the higher thr. If the best smoothed Δ is ≤ 0, the rule is never-stop. One rule per policy, pooled over tasks.
- **Accept thresholds, every judge** (TOPReward, Robometer, cut verifier, continued verifier):
  - One global threshold per judge, per stopper, per policy.
  - Candidates: 401 quantiles of the training scores at the stop, plus never-accept.
  - Objective: expected success of the 3-attempt retry (third attempt forced) on the training pool. Training has one attempt per instance, so attempts within a task are treated as exchangeable. For task j, with a = P(accept and Y), p = P(accept) and y = P(Y), success = a + (1−p)a + (1−p)²y, and the expected number of attempts is 1 + (1−p) + (1−p)². Tasks are weighted equally.
  - Y is the predicate at the stop (logged trace, the LIBERO rule), with the fail rule.
  - Ties go to fewer expected attempts.
  - Verifier scores are OOF. The StayDone accept uses OOF stop times.
- **Judge readouts.** TOPReward: s_top or yn. Robometer: succ_last or prog_last. For each judge, policy and stopper, the readout with the higher training objective is used. A tie goes to yn or succ_last.

## 6. Zero-shot judges (StayDone/code/reward_panel, LIBERO readouts and prompts unchanged)
- **Input.** Head camera only (the counterpart of the LIBERO agent view). The prefix is cut at the stop and contains the stored frames t = 10, 20, ..., cut. TOPReward uses all of them (LIBERO used every 10 steps plus the last frame) as a 2 fps video. Robometer uses 16 uniformly spaced frames from the same set.
- **Instruction.** The RoboEval task-description table, identical for both policies, e.g. "Grip the kitchen pot by its handles and raise it above the table."
- **Scored cuts.** Training pool and test at each task's timer T_task, the only judge rows.

## 7. Retry
A retry resets the simulator to the identical initial state and draws new policy noise. Attempts are r0, r1 and r2 of the same seed. Results are averaged over the 6 attempt orders, as on LIBERO-Plus.

## 8. Reported
- One table per policy with rows 1–10. Each row shows persistent success, predicate at the stop, held through the freeze, mean attempts, and policy steps summed over attempts.
- Per-task persistent success for every row.
- Table V-style keep rates at the timer stop and at the StayDone stop, by attempt history:
  - never succeeded by the stop;
  - succeeded but lost by the stop;
  - success at the stop but lost in the freeze;
  - holds.
  These are given for each accepting row, together with the counts in each category.
- Replay mismatch counts.
- Test attempt-1 first success by N, set against the published numbers.
- No statistics (no intervals or tests).

## 9. Deviations from LIBERO-Plus (disclosed)
- **Training pool.** One attempt per instance (LIBERO: 3). The retry objective uses the exchangeable closed form instead of real triples.
- **Frames.** Stored every 10 steps only, so frame 0 is missing from the judges' prefixes. The cut verifier's first-success frame is rendered by replay.
- **Cameras.** 3 verifier cameras (head plus both wrists) against 2 on LIBERO (agent view plus wrist).
- **Freeze.** It differs between the two policies (section 1).
- **Labels.** π0.5's post-N training frames come with the time input clamped at N. Primary test decisions use no step past N.
- **Timer objective.** Persistent success (predicate at T and at the end of the freeze) rather than the predicate at T.
