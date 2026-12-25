# GPU setup

Use an allocated Linux GPU machine with Git, NVIDIA drivers, EGL graphics libraries, `cmake` and `uv`. Installs and
downloads can run on a login node. Run everything else through the scheduler. No physical robot is needed.

## 1. Check a fresh checkout

Run from the repository root. The default work area is ignored by Git. Set `STAYDONE_WORK` to a dedicated absolute scratch path if needed. The [manual GitHub check](.github/workflows/paired-checks.yml) uses synthetic examples and needs no simulator or weights.

```sh
export STAYDONE_WORK="${STAYDONE_WORK:-$PWD/inputs/paired}"
export TF_DIR="$PWD/code/experiments/transfer_followup"
uv venv --python 3.12 "$STAYDONE_WORK/analysis"
export ANALYSIS="$STAYDONE_WORK/analysis/bin/python"
uv pip install --python "$ANALYSIS" -r "$TF_DIR/requirements-pairs.txt"
"$ANALYSIS" -m unittest discover -s "$TF_DIR/pilot"
"$ANALYSIS" -m unittest discover -s code/experiments/calvin_handoff
```

## 2. Locate training data or regenerate it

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
PYTHONPATH="$STAYDONE_WORK/openpi/examples/libero:$STAYDONE_WORK/openpi/third_party/libero" "$STAYDONE_WORK/libero-client/bin/python" \
  "$TF_DIR/pilot/run_collect.py" --output "$STAYDONE_WORK/smoke" --splits train \
  --trials 1 --hold --train-holds --preflight
```

Check for three completed rollouts and no restore errors. Then use a separate training directory. Do not merge the smoke data into training.

```sh
PYTHONPATH="$STAYDONE_WORK/openpi/examples/libero:$STAYDONE_WORK/openpi/third_party/libero" "$STAYDONE_WORK/libero-client/bin/python" \
  "$TF_DIR/pilot/run_collect.py" --output "$LIBERO_TRAIN" --splits train \
  --trials 40 --hold --train-holds
```

## 3. Check decision coverage before GPU scoring

Use a new output directory. Add further non-overlapping input directories after `--input` if the archive is sharded.

```sh
export PAIR_OUTPUT="$STAYDONE_WORK/pairs-v1"
"$ANALYSIS" "$TF_DIR/pilot/paired_stops.py" \
  --input "${LIBERO_TRAIN:?Set the training directory}" --output "$PAIR_OUTPUT" --export-clips
```

Inspect `coverage.json`. The expected 1,600 comparisons come from 800 resets. `extra_over_task_and_time` counts the additional correct decisions perfect foresight could make over the best fixed choice in each task and time. If it is zero, there is no room to improve that reference on this grid. Check denser boundaries before spending GPU time. `labels.json` holds the outcomes separately from the camera inputs. Archive checks alone cannot verify physics replay.

## 4. Score one reset, then the full set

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
