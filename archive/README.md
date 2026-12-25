# Archive

Finished or dropped studies. Nothing here is part of the current [plan](../README.md). The folder was moved in one
piece from `code/experiments/stop_or_continue`, because its scripts import each other. Paths recorded inside old logs
and manifests still use the old location.

| Path | What it was |
|---|---|
| [stop_or_continue/](stop_or_continue/) | RoboEval studies of fixed timers, gripper release and continued action |
| [overnight_2026_12_14/](stop_or_continue/overnight_2026_12_14/), [multistage_2026_12_15/](stop_or_continue/multistage_2026_12_15/) | Dated follow-ups with frozen inputs |
| [handoff/](stop_or_continue/handoff/) | ToyBlocks boundary test. The simulator was never connected |
| [offline/](stop_or_continue/offline/), [yam/](stop_or_continue/yam/) | Recorded RoboColosseum and YAM checks |

What they taught us:

- On [128 training starts](stop_or_continue/results/release_history_2026-12-14/opportunity.json), choosing between a timer and a
  guarded release per task scored 115. Perfect choice per scene could only match it.
- On the [same starts](stop_or_continue/multistage_2026_12_15/evidence/decision_coverage.json), stopping early won 23
  times, continuing won 4 and 101 were ties.
- A [first model of that difference](stop_or_continue/multistage_2026_12_15/evidence/intervention.json) scored 42 of 64 on
  held-out tasks. Always stopping early scored 56.

To run the scripts or tests, put `archive/stop_or_continue` on `PYTHONPATH`. The full earlier plan, including the
ToyBlocks protocol, is the README at commit `aadc50c`.
