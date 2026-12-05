# Hold-outcome follow-up

These outputs describe the completed December 5 experiments. Appendix H reports this study separately from the main fixed-stop data ablation and the original cross-task experiments.

- `pilot_disagreements.json` and `scaled_disagreements.json` count changes between current-state and 100-step hold labels. The scaled replay covers 800 LIBERO rollouts and 5,142 training clips.
- `stopping_results.json` preserves operating points, timer controls, intervals, and the paired 1k settings. The dense LIBERO-10 test has 500 rollouts and 20 candidate stops. The original fixed sweep has 200 rollouts at stops 260, 390 and 520.
- `mixed_data_results.json` records the approximately equal-size LIBERO-only and LIBERO + RoboEval comparison. `label_checks.json` reports label stability and hold-length sensitivity.
- Per-rollout scores and predictions are in the original experiment bundle. Raw rollouts, weights and training clip manifests live with the experiment inputs and GPU outputs.

The RoboCasa TOPReward export uses the dense LIBERO-Goal calibration set. Its thresholds and achieved calibration stop fractions are identical to the dense LIBERO export at all eight targets. RoboCasa contributes only the test rollouts in these exports.

## Running the follow-up scripts

Run from `code/experiments/transfer_followup/`. Use the LIBERO/OpenPI collection environment for replay, the Robometer CUDA environment with PEFT for LoRA, and the pinned CPU analysis dependencies for the stopping analysis. Use new output directories for the replay and event-stop features.

```bash
python scripts/replay_stops.py --input "$RUN1_RAW" --output "$REPLAY_RAW" \
  --attempts 0-19 --mimic-history
python pilot/score.py --input "$REPLAY_RAW" --output "$REPLAY_FEATURES" --hold-checkpoints
python scripts/analyze_stopping.py --train "$REPLAY_FEATURES" \
  --calib "$DENSE_EVAL_FEATURES" --test "$DENSE_EVAL_FEATURES" --out dense_heads.json
```

Replay each saved collection with its own attempt order and environment history. The second half of the 800-rollout dataset comes from the dense collection. Save its additional attempts to the scaled data set only after replaying the prior attempts needed to reproduce that history. The replay checks recorded traces and hold labels. The scorer reads each rollout's checkpoint list and accepts legacy files with the same labels stored in metadata.

For the paired 1k comparison, run `scripts/lora_train.py` once with `--objective goal_now` and once with `--objective goal_after_hold`. Use the same source directory and starting checkpoint, `--budget 1000 --seed 0 --epochs 3 --accum 16 --lr 1e-4`, and separate output directories. Save the generated `data_manifest.json`. The paired run in the export used 50 clips per training task and 188 updates. The scripts expect access to the experiment's raw input files and pretrained checkpoint.
