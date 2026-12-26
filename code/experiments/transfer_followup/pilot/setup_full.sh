#!/usr/bin/env bash
set -euo pipefail

# Install only the selected components under a dedicated writable root.
role=${1:-all}
case "$role" in
    collect|score|all) ;;
    *) echo "Usage: bash setup_full.sh [collect|score|all]" >&2; exit 2 ;;
esac
command -v uv >/dev/null || { echo "Install uv before setting up the GPU environments." >&2; exit 1; }
root=${STAYDONE_WORK:-"$PWD/inputs/paired"}
mkdir -p "$root"
root=$(cd "$root" && pwd -P)
export HF_HOME=${HF_HOME:-"$root/hf"}
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT

clone_revision() {
    repo=$1
    commit=$2
    destination=$3
    if [[ ! -e "$destination" ]]; then
        git init "$destination"
        git -C "$destination" remote add origin "$repo"
    fi
    if [[ ! -d "$destination/.git" || $(git -C "$destination" remote get-url origin) != "$repo" ]]; then
        echo "Unexpected checkout at $destination. Choose another STAYDONE_WORK." >&2
        exit 1
    fi
    if ! git -C "$destination" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$destination" fetch --depth 1 origin "$commit"
        git -C "$destination" checkout --detach FETCH_HEAD
    fi
    if [[ $(git -C "$destination" rev-parse HEAD) != "$commit" ]]; then
        echo "Existing checkout differs from the pinned commit at $destination." >&2
        exit 1
    fi
}

setup_collection() (
    clone_revision https://github.com/Physical-Intelligence/openpi.git 215abfb217dbac7d5f1273282331b9b1866c0479 "$root/openpi"
    cd "$root/openpi"
    git submodule update --init --depth 1 third_party/libero
    GIT_LFS_SKIP_SMUDGE=1 uv sync --no-dev --python 3.11
    uv venv --allow-existing --python 3.8 "$root/libero-client"
    uv pip sync --python "$root/libero-client/bin/python" examples/libero/requirements.txt third_party/libero/requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match
    uv pip install --python "$root/libero-client/bin/python" --no-deps \
        -e packages/openpi-client -e third_party/libero websockets==13.1 msgpack==1.0.8

    libero_root="$PWD/third_party/libero/libero/libero"
    mkdir -p "$root/libero-config"
    printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/datasets\nassets: %s/assets\n' \
        "$libero_root" "$libero_root" "$libero_root" "$libero_root" "$libero_root" > "$root/libero-config/config.yaml"
)

setup_scoring() (
    clone_revision https://github.com/robometer/robometer.git 352d160389daa964788de1ec933d1925f3a6de4f "$root/robometer"
    cd "$root/robometer"
    uv sync --extra robometer --no-dev --python 3.10
    uv pip install scikit-learn
    uv pip uninstall --python .venv/bin/python torchao

    checkpoint=$(.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-VL-4B-Instruct')  # Robometer loads its base model by name.
print(snapshot_download('robometer/Robometer-4B', revision='beef63bc914c5c189329d49c6d712d96d632aa34'))
PY
    )
    native="$root/robometer-native"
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
)

if [[ "$role" != score ]]; then setup_collection; fi
if [[ "$role" != collect ]]; then setup_scoring; fi
echo "Prepared $role in $root"
