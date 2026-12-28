# Unseen tasks on RoboEval: protocol

Fixed on 28 December 2026, before any outcome on the test runs was read. This is the third and last round of the
unseen-task test. Rounds 1 and 2 used LIBERO and did not pass.

**Question.** On a RoboEval task it never trained on, does the verifier keep more finished work than simple rules?

**Why RoboEval.** On LIBERO, a timer fitted on other tasks keeps 91.4% of goals and a perfect stop 96.8%, so little is
left to gain. On 200 development runs of Rho, a timer fitted on the other tasks succeeds 54.0% of the time, running to
the limit 60.0% and a perfect stop 72.5% (`timer_room.py`, success read at the stop).

## Data

| | Rho | Challenge winner (π0.5) |
|---|---|---|
| Time limit | 250 steps on every task | 200 to 800 steps, set by the benchmark |
| Training runs | 100 per task, seeds from 5,000,000 | 100 per task, seeds from 3,000,000 |
| Test runs | 50 starts per task, 3 attempts each, seeds from 5,030,000 | The same, seeds from 3,030,000 |

- All runs continue past success to 1.5 times the limit. Camera frames are saved every 10 steps.
- Each task is left out in turn. The two book tasks share a scene, so they are left out together.
- Models, features and settings may be chosen freely on the training runs, always with the tested task left out. They are
  then frozen and scored on the test runs once.

## Compared on the first attempt

- **Verifier:** stops when it predicts the goal will hold, or at the limit.
- **Borrowed timer:** the best fraction of the time limit on the other tasks.
- **Zero-shot judge:** Robometer's own success score, with its threshold tuned on the other tasks.
- **Run to the limit.**
- For reference only: a timer fitted on the tested task, and a perfect stop.

Every rule stops by the limit. Success means that the goal is true after replaying the actions to the stop and then
holding still for 100 steps. A run that the simulator ended early counts as a failure from that point on.

## Pass mark

Average over the eight tasks and both policies. The verifier must beat the borrowed timer, the judge and running to the
limit. The 95% interval of each gain, resampled by task, must stay above zero. It must use no more steps on average than
the borrowed timer. This is the mark set on 25 December, with running to the limit added.

If it fails, the paper claims known tasks only and reports unseen tasks as a limit.

Also reported, without a pass mark: each policy alone, up to three attempts with the verifier's keep-or-retry decision,
and a verifier trained on one policy and tested on the other.
