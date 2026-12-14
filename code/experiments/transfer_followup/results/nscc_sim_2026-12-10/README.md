# StayDone simulation results, 10 December 2026

## YAM box task

The released MolmoAct2 bimanual YAM policy ran for 2,000 control steps per episode on `BimanualYAMPutEverythingInBox-v1`. The test used 20 fresh seeds, 51–70. Eleven episodes reached the goal and all eleven met it at the deadline. Two test episodes lost the goal after reaching it and later recovered. On NSCC, camera observations used software rendering and policy inference ran on H200 GPUs.

The fixed-stop test replayed 11 checkpoints per episode, with all 220 replays verified. The controller stops at the first scheduled checkpoint that meets its source threshold, with a deadline fallback. The outcome is the released task predicate at the end of a 90-step, three-second hold. Each method uses the same checkpoint labels. Thresholds were locked on source data. The timer matched to each method uses the method’s empirical distribution of stop times and chooses times independently of episode scores. Intervals in the JSON bootstrap whole seeds and describe this one task.

| Method | After-hold successes | Mean stop step | Early stops without after-hold success | Matched-time timer expected success | After-hold AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deadline | 11/20 | 2,000.0 | 0 | 55.0% | |
| TOPReward | 11/20 | 1,816.5 | 0 | 51.3% | .980 |
| Frozen Robometer | 11/20 | 1,503.5 | 1 | 43.3% | .998 |
| LIBERO continued-data head | 11/20 | 2,000.0 | 0 | 55.0% | .509 |
| LIBERO cut-data head | 11/20 | 1,302.5 | 4 | 36.0% | .990 |
| Mixed-source continued-data head | 11/20 | 1,968.0 | 0 | 55.0% | .712 |
| Mixed-source cut-data head | 11/20 | 1,170.5 | 7 | 31.8% | .994 |

Frozen Robometer preserved the deadline’s success count and reduced the mean stop by 496.5 steps. The mixed-source cut-data head stopped earlier overall and had six more failed early stops than Robometer. On the eleven runs that succeeded at the deadline, the two methods’ mean stop steps were 1,151 and 1,170, respectively. Both continued-data heads stopped close to the deadline. Goal-now and after-hold labels agreed on all 220 fixed stops.

Targeted replays chose the step immediately before the first loss in seeds 53 and 69 after inspecting the complete trajectories. The losses lasted 167 and nine control steps. Holding and continuing both ended with the goal absent in seed 53 and with the goal present in seed 69. In seed 69, the hold branch spent eight ticks outside the goal and continuation spent nine ticks outside it.

- [Checkpoint scores, labels, and paired stopping results](yam_test_stopping_results.json)
- [Targeted loss-event replays](yam_undo_events.json)

The model revision was `8dcbed66f2380e4393189c303ea72488eb9e63c2`. PBS jobs on `pbs201` were `71917` for collection, `71918` for fixed-stop replays, `71919` for TOPReward, `71920` for Robometer, `71926` for the comparison, and `71981` for event replays.

### Target calibration diagnostic, 11 December 2026

This check used six different seeds from the same YAM task, 45–50, to set thresholds for four time budgets. We chose the threshold that came closest to each mean development stop budget using only development scores and times. We then applied it unchanged to seeds 51–70. The models and checkpoint schedule stayed fixed.

At a development budget of 1,600 steps, Robometer reached **11/20 at a mean of 1,695 steps**, with zero failed early stops. The mixed-source continued head reached **9/20 at 1,390 steps** with six failed early stops. The LIBERO continued head reached **9/20 at 1,615 steps** with five failed early stops. Both cut heads and TOPReward retained 11/20 and took between 1,736 and 1,756 steps at this setting. The mixed-source continued head only matched the deadline count at the slowest of the four settings, at a mean of 1,958 steps. These results cover a single task and six calibration runs.

- [Six development seeds and checkpoint scores](yam_development_stopping_results.json)
- [Calibration thresholds and test curves](yam_target_calibration.json)

## MolmoSpaces placement pilot

MolmoBot-DROID ran on 12 released placement episodes from 12 different houses, with a 600-step horizon. The simulator used its supported January 2026 Objaverse assets. Its evaluator warns that some assets may differ from the original October 2025 benchmark version. Eight episodes reached the goal and seven had it at the deadline. Two lost the goal after reaching it. The paintbrush reached the tray, lost the predicate several times, and later recovered. The handheld scanner met the tin placement predicate for eight policy steps and finished outside the goal.

All 12 saved continuation forks reproduced the original trajectory. Seven episodes reached the prespecified fork criterion of ten consecutive successful checks. On those seven episodes, both holding and continuing preserved success through the 30-step window, about two seconds.

The two targeted replays forked immediately before each trajectory’s first loss. Both reproduced the original goal trace and verified the recorded arm position at the fork to within `1e-5` radians. Both holds and both continuations finished outside the goal. The paintbrush met the predicate for five of 30 steps in each branch. The scanner met it for zero steps in either branch.

- [Per-house success traces and paired outcomes](molmospaces_development_results.json)
- [Targeted loss-event replays](molmospaces_undo_events.json)

The MolmoBot-DROID model revision was `cbe6ec358958d07ddfb20d3aa54e560e9e1b18c9`. The MolmoSpaces simulator revision was `cd23becebcf72dd93a4aa5872a60802d5eff03ef`. PBS jobs on `pbs201` were `71915[]` for collection and paired forks, `71959` for aggregation, and `72137` for event replays.

## RoboEval archive check, 11 December 2026

The original same-timer retry tables give the continued verifier a **3.33-point** after-hold success gain over the cut verifier on the challenge-winning π0.5 policy and a **5.95-point** gain on Rho. Using the rounded per-task values, the gains are approximately **0.58** and **5.80 points** after excluding the two tasks with the highest frequency of sustained success followed by loss for each policy. Those exclusions are CubeHandover and StackTwoBlocks for π0.5, and LiftTray and StackTwoBlocks for Rho. The existing tables used different training-frame counts and positives across arms. The arithmetic checks are descriptive and require paired trial outcomes for uncertainty intervals. [π0.5 tables](../../../../roboeval/results/results_pi05.txt) · [Rho tables](../../../../roboeval/results/results_rho.txt)

The local transfer archive contains 48 natural RoboEval trajectories represented by Robometer features at fixed stops and just one sampled checkpoint that is false after earlier success. It also contains a constructed undo probe. A controlled replication of the manuscript’s DINOv2 ablation needs the original per-attempt rollouts and features, or a fresh collection from the released challenge winner. The decisive comparison pairs the same positive frames with equally many pre-success or naturally undone negatives, fixes the timer and retry rules, and measures the per-task effect on identical test attempts.

### RoboEval collection smoke test, 13 December 2026

The winning π0.5 policy ran two seeds each of CubeHandover and StackTwoBlocks for 600 control steps. All four deadline replays and all four early replays reproduced the recorded predicates exactly. The early branch stopped at the first ten consecutive successful checks chosen from the simulator trace. Four of four early stops and one of four deadline stops had the goal after the 100-step hold. This tests the collection and replay pipeline with access to ground truth at the early stop. [Verified hold traces](roboeval_smoke_verified_holds.jsonl)

The DINOv2-B/14 job saved 60 checkpoints per trajectory, with 51 tokens per checkpoint across the head and wrist cameras. PBS jobs on `pbs201` were `84480` for collection and replay and `89808` for feature extraction. The simulation used the challenge release at `c8b7959` with the published policy revision `2bc39d46f595713c9e2f97007b4267473c01ca14`. The smoke test has four distinct seed–task cases.

### Controlled RoboEval run submitted on 13 December 2026

Each of the eight task families has 16 training attempts, six calibration scenes with three attempts each, and ten test scenes with three attempts each. The splits use disjoint seed ranges. Both training arms share the positive frames and the total number of negatives on every rollout. The second arm replaces up to four pre-success negatives per rollout with naturally undone states from the same rollout. Each arm uses the same three initialization seeds and 30 epochs.

The comparison uses the original per-task timers and 100-step holds. Thresholds are selected on the calibration scenes to maximize after-hold success over the same three-attempt rule. The report records per-task keep rates, elapsed policy steps, paired differences, and a sensitivity check excluding CubeHandover and StackTwoBlocks. [Collection and feature jobs](roboeval_collection_jobs.tsv)

The StackSingleBookShelf collector timed out with 62 of 64 attempts saved. Recovery retained those attempts and reran the two missing test attempts at their original scene seeds. All 512 attempts and feature files are present. All 240 test attempts replayed exactly to their timers, and all 80 test scenes entered the comparison. PBS analysis job `90750.pbs201` finished successfully.

### Controlled RoboEval results

Each arm trained on 490 identical positive frames and 897 negatives from the same 128 training rollouts. The undo-negative arm replaced 196 pre-success negatives with natural undo negatives. The 100-step hold outcome and the accept decisions were scored over all six retry orders for each of the 80 test scenes.

| Method | After-hold success | Mean attempts | Mean policy steps |
| --- | ---: | ---: | ---: |
| Fixed timer, one attempt | 90.83% | 1.000 | 225.0 |
| Pre-success negatives | 93.75% | 1.175 | 250.4 |
| Undo negatives | 93.33% | 1.125 | 240.9 |

The paired gain from adding undo negatives was **−0.42 percentage points**, with a task-and-scene bootstrap 95% interval of **−3.54 to +2.71 points**. Each arm accepted six of the twelve attempts that reached the goal and lost it by the timer. The undo arm gained five points on StackTwoBlocks and lost about eight points on CubeHandover. The other six tasks had identical aggregate success in both arms. The timer already produced 218 successful holds out of 240 test attempts.

- [Paired outcomes and keep rates](roboeval_undo_control_report.json)
- [Matched training frames](roboeval_undo_control_matched_frames.json)
