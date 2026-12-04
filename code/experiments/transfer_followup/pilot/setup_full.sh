#!/usr/bin/env bash
set -euo pipefail

run=/workspace/staydone-heldout-snapshots
cd "$run"
export UV_CACHE_DIR=/workspace/staydone-install-cache
export UV_PYTHON_INSTALL_DIR=/workspace/staydone-python
export UV_LINK_MODE=hardlink HF_HOME=/workspace/hf
apt-get update -qq
apt-get install -y -qq libosmesa6 libgl1 libegl1 libglib2.0-0t64
command -v uv >/dev/null || python -m pip install uv

clone_revision() {
    repo=$1
    commit=$2
    destination=$3
    if [[ ! -d "$destination/.git" ]]; then
        git init "$destination"
        git -C "$destination" remote add origin "$repo"
    fi
    if [[ $(git -C "$destination" rev-parse HEAD 2>/dev/null || true) != "$commit" ]]; then
        git -C "$destination" fetch --depth 1 origin "$commit"
        git -C "$destination" checkout --detach FETCH_HEAD
    fi
}

clone_revision https://github.com/Physical-Intelligence/openpi.git 215abfb217dbac7d5f1273282331b9b1866c0479 /workspace/openpi
cd /workspace/openpi
git submodule update --init --depth 1 third_party/libero
GIT_LFS_SKIP_SMUDGE=1 uv sync --no-dev --python 3.11
uv venv --allow-existing --python 3.8 /workspace/libero-client
uv pip sync --python /workspace/libero-client/bin/python examples/libero/requirements.txt third_party/libero/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match
uv pip install --python /workspace/libero-client/bin/python --no-deps \
    -e packages/openpi-client -e third_party/libero websockets==13.1 msgpack==1.0.8

libero_root="$PWD/third_party/libero/libero/libero"
mkdir -p /workspace/libero-config
printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/datasets\nassets: %s/assets\n' \
    "$libero_root" "$libero_root" "$libero_root" "$libero_root" "$libero_root" > /workspace/libero-config/config.yaml

clone_revision https://github.com/robometer/robometer.git 352d160389daa964788de1ec933d1925f3a6de4f /workspace/robometer
cd /workspace/robometer
uv sync --extra robometer --no-dev
uv pip install scikit-learn
uv pip uninstall --python .venv/bin/python torchao

checkpoint=$(.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download('robometer/Robometer-4B', revision='beef63bc914c5c189329d49c6d712d96d632aa34'))
PY
)
native=/workspace/hf/robometer-native
mkdir -p "$native"
for file in "$checkpoint"/*; do
    name=${file##*/}
    if [[ "$name" == config.yaml ]]; then
        sed 's/use_unsloth: true/use_unsloth: false/' "$file" > "$native/config.yaml"
    else
        ln -sfn "$file" "$native/$name"
    fi
done
grep -q 'use_unsloth: false' "$native/config.yaml"
touch "$run/setup.ok"
