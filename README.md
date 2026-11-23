# StayDone: Learning to Verify Task Completion Beyond First Success

Code and paper for StayDone (RSS 2027 submission).

- `paper/` — LaTeX source (`main.tex`; `main_named.tex` builds the named version), bibliography, built PDFs, and the figures used in the paper. `paper/figures/src/` regenerates the plots; `paper/figures/ai_layout/` composites real simulator renders into figure layouts.
- `code/verifier/` — the StayDone verifier: feature extraction, cross-fitted training, stop/accept rules, evaluation scripts; `code/verifier/results/` holds the result tables the paper reports.
- `code/rollouts/` — fixed-horizon rollout, replay and hold scripts for FastWAM and π0.5 on LIBERO-Plus.
- `code/breadth/` — no-break rollouts of several released policies on standard LIBERO (Table I).
- `code/analysis/`, `code/reward_panel/` — analysis and reward-model scoring scripts.
- `docs/` — writing notes.

Large data (rollouts, features, checkpoints, simulator assets) is not tracked.

Build the paper: `cd paper && latexmk -pdf main.tex`.
