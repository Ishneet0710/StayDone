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
| 4 | It helps on uninterrupted CALVIN sequences | Not started |

**Pass mark for part 3, fixed on 25 December 2026.** On unseen tasks, beat both a generic timer (a fixed fraction of the
time limit) and the best zero-shot judge in success after a 100-step hold. Use no more steps on average than the timer.
The 95% interval of each gain, resampled by task, must stay above zero. If this fails, the paper claims known tasks
only and reports the transfer result as a limit.

### Next steps

1. Collect denser stops where undoing is common. LIBERO-Goal comes first, with a [hold every 40
   steps](code/experiments/transfer_followup/pilot/collect_dense.py), then RoboEval and a second policy. Prefer more tasks
   over more repeats.
2. For each set, compare the best timers with a perfect stop before spending GPU time on scoring or training.
3. Train the verifier. Leave out whole tasks, then a policy, then a benchmark chosen before training.
4. Write the [CALVIN](code/experiments/calvin_handoff/README.md) driver and run its eight-start pilot.
5. Update the paper with whichever claims passed.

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
| [calvin_handoff/](code/experiments/calvin_handoff/) | CALVIN protocol and starts |
| [verifier/](code/verifier/), [rollouts/](code/rollouts/), [roboeval/](code/roboeval/), [reward_panel/](code/reward_panel/), [analysis/](code/analysis/), [breadth/](code/breadth/) | Code and results behind the submitted paper |
| [archive/](archive/README.md) | Finished or dropped studies, kept for the record |
