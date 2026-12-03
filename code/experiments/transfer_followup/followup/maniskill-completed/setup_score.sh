#!/bin/bash
set -euo pipefail
root=$PWD
export HF_HOME=$root/hf UV_CACHE_DIR=/tmp/staydone-uv-cache UV_LINK_MODE=hardlink
command -v uv >/dev/null || python -m pip install -q uv
git init /tmp/staydone-rbm
git -C /tmp/staydone-rbm fetch --depth 1 https://github.com/robometer/robometer.git 352d160389daa964788de1ec933d1925f3a6de4f
git -C /tmp/staydone-rbm checkout --detach FETCH_HEAD
cd /tmp/staydone-rbm
uv sync --extra robometer --no-dev
uv pip uninstall --python .venv/bin/python torchao
checkpoint=$(.venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("robometer/Robometer-4B", revision="beef63bc914c5c189329d49c6d712d96d632aa34"))')
mkdir -p "$root/native"
for file in "$checkpoint"/*; do
  name=${file##*/}
  if [[ "$name" == config.yaml ]]; then sed 's/use_unsloth: true/use_unsloth: false/' "$file" > "$root/native/$name"; else ln -sfn "$file" "$root/native/$name"; fi
done
grep -q 'use_unsloth: false' "$root/native/config.yaml" && touch "$root/rbm.ok"
