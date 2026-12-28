# StayDone

Robot policies can reach a goal and then undo it, because they keep moving. Benchmarks that end the episode at first
success never see this. StayDone measures the failure and learns to stop it without retraining the policy.

**The question for the paper.** If the robot stops now, will the condition that needs to be true stay true, and can one
model answer that on tasks and policies it has never seen?

## Method

One verifier takes the camera history and a condition written in words, such as "the block is in the drawer". It
predicts whether the condition will still hold after the robot stops. The same prediction makes three decisions.

| Decision | Rule |
|---|---|
| Stop | The goal is predicted to hold |
| Keep or retry | After stopping, the goal is still predicted to hold |
| Hand off | The condition the next skill needs is predicted to hold |

Labels come from simulation. Run a frozen policy past first success, stop it at many points, hold still, and record
whether the condition survives. No human labelling is needed.

## Plan

| Part | Claim | Status |
|---|---|---|
| 1 | Policies undo their own success, and holding still prevents most of it | Done in simulation |
| 2 | Training on what happens after stopping gives a better verifier | Shown on known tasks |
| 3 | One verifier works on unseen tasks, an unseen policy and an unseen benchmark | **Open. Decides the paper** |
| 4 | It notices failed steps in uninterrupted CALVIN sequences | Driver works. Sequence test not started |

**Pass mark for part 3, fixed on 25 December 2026.** On unseen tasks, beat both a generic timer (a fixed fraction of the
time limit) and the best zero-shot judge in success after a 100-step hold. Use no more steps on average than the timer.
The 95% interval of each gain, resampled by task, must stay above zero. If this fails, the paper claims known tasks
only and reports the transfer result as a limit.

### Next steps

1. Run the third and last round of the unseen-task test on RoboEval, under a [fixed protocol](code/experiments/roboeval_unseen/PROTOCOL.md).
   Both policies undo their work often there, and a timer fitted on other tasks fails.
2. If it passes, repeat it once on a benchmark that was never used for tuning.
3. Use [CALVIN](code/experiments/calvin_handoff/README.md) sequences to test whether the verifier notices a failed step and
   retries it. The pilot found no sign that the next skill changes when to hand off.
4. Update the paper with whichever claims passed.

### Rules for every comparison

- Split by scene reset before making training examples. Freeze thresholds before testing.
- Always report a timer, a gripper or motion cue, and zero-shot judges next to the model.
- LIBERO-10 has already been inspected, so it counts as development data. Final claims need fresh scenes.
- Report success, mean steps, rescues, harms and false approvals. Record negative results.

**Out of scope for this paper:** ToyBlocks, choosing training data by model disagreement, and fine-tuning the backbone.

## What we know

| Finding | Evidence |
|---|---|
| Same state, 100 steps later: the RoboEval winner keeps the goal in 98.7% of held branches and 80.1% of continued ones | [Paper](paper/main.tex) |
| On known RoboEval tasks, one attempt succeeds 94.0% of the time against 87.3% for a per-task timer. With retries, 97.3% | [Paper](paper/main.tex) |
| On known LIBERO-Plus tasks, learning helps the keep-or-retry decision more than the stopping time | [Paper](paper/main.tex) |
| On held-out LIBERO-Plus tasks, the verifier trails a timer plus zero-shot judge: 49.7% against 52.4% and 70.4% against 78.3%. That timer was fitted on the target tasks | [Paper](paper/main.tex) |
| On 800 LIBERO-Spatial and Object rollouts, always stopping at step 260 keeps 779 goals. Running to step 520 keeps 723. The best of the three tested stops for each rollout keeps 786, so these tasks leave almost nothing for a learned stop to gain | [Coverage](code/experiments/transfer_followup/results/coverage_2026-12-25/coverage.json) |
| On 400 LIBERO-Goal rollouts with each task left out in turn, the after-hold model gets 87.7% at step 235, a zero-shot judge 84.3% at 367, a timer 80.5% at 200 and a perfect stop 96.0%. The gain over the timer is 7.2 points with an interval of −4.2 to +27.5, so the pass mark is not met | [Results](code/experiments/transfer_followup/results/unseen_goal_2026-12-26/result.json) |
| Round 2: 1,600 rollouts on 40 LIBERO tasks, with each group of similar tasks left out in turn. The after-hold model keeps 89.4% of goals, or 89.8% with deliberately undone goals in training. A timer scaled to each time limit keeps 91.4% and a perfect stop 96.8%. The pass mark is not met | [Results](code/experiments/transfer_followup/results/unseen_families_2026-12-27/result.json) |
| On eight known tasks, one model per task: detailed two-camera features of the latest frame keep 86.3%, the Robometer features 81.9% and a per-task timer 85.3% | [Results](code/experiments/transfer_followup/results/unseen_families_2026-12-27/closer_look.json) |
| Exploratory: after the timer stops, the after-hold model ranks kept goals above failures 89% of the time on left-out groups, against 64% for a zero-shot judge. Inside three of four hard tasks it is near chance | [Results](code/experiments/transfer_followup/results/unseen_families_2026-12-27/check_after_timer.json) |
| LIBERO-PRO with moved objects: from 600 saved moments on 40 tasks, π0.5 tried carrying on, stopping, backing up and going home to retry. None of them ever worked in 77% of the moments. Always carrying on succeeds 13.8% of the time, the best fixed rule 15.5% and a perfect choice at every moment 17.5% to 19.1%. Learning to choose among these options is dropped | [Results](code/experiments/choose_option/results/libero_pro_swap_2026-12-28.json) |
| On 500 LIBERO-10 rollouts, the after-hold model gets 80.2% at 465 steps. A timer at 85% of the limit gets 82.8% at 442 | [Results](code/experiments/transfer_followup/results/hold_objective_2026-12-05/stopping_results.json) |

The held-out LIBERO-Plus and LIBERO-10 rows are why part 3 decides the paper. All results use simulator success checks.

**Closest work.** [Knowing When to Stop](https://arxiv.org/abs/2612.19947v2) predicts the outcome of a physical hold.
[SparkVLA](https://arxiv.org/abs/2608.16172) ranks stopping against action prefixes.
[ViSkill](https://arxiv.org/abs/2307.16503) uses the value of the next skill.

## Repository

| Path | Contents |
|---|---|
| [SETUP.md](SETUP.md) | GPU environments, rollout collection, coverage check and scoring |
| [paper/](paper/) | Submitted manuscript, appendix and figures. Build with `cd paper && latexmk -pdf main.tex` |
| [transfer_followup/](code/experiments/transfer_followup/) | Current collection, pairing and transfer experiments |
| [roboeval_unseen/](code/experiments/roboeval_unseen/) | The last unseen-task test: protocol and code |
| [choose_option/](code/experiments/choose_option/) | Four options tried from the same state on LIBERO-PRO |
| [calvin_handoff/](code/experiments/calvin_handoff/) | CALVIN protocol and starts |
| [verifier/](code/verifier/), [rollouts/](code/rollouts/), [roboeval/](code/roboeval/), [reward_panel/](code/reward_panel/), [analysis/](code/analysis/), [breadth/](code/breadth/) | Code and results behind the submitted paper |
| [archive/](archive/README.md) | Finished or dropped studies, kept for the record |
