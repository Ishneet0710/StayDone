#!/usr/bin/env bash
set -euo pipefail
cd /workspace/staydone-roboeval
export HF_HOME=/workspace/staydone-roboeval/hf
export UV_CACHE_DIR=/tmp/staydone-uv-cache
export UV_PYTHON_INSTALL_DIR=/tmp/staydone-python
export UV_LINK_MODE=copy
command -v uv >/dev/null || python -m pip install -q uv

case "$1" in
    sim)
        apt-get update -qq
        apt-get install -y -qq libosmesa6 libgl1 libegl1 libglib2.0-0t64 git-lfs
        if [[ ! -d roboeval/.git ]]; then
            git clone --depth 1 --branch corl2026-challenge https://github.com/Robo-Eval/RoboEval.git roboeval
        fi
        git -C roboeval submodule update --init --depth 1
        python -m venv --system-site-packages /tmp/staydone-roboeval-env
        envpy=/tmp/staydone-roboeval-env/bin/python
        sed -i 's|https://git@github.com|https://github.com|' roboeval/pyproject.toml
        uv pip install --python "$envpy" -e roboeval 'opencv-python-headless<4.12' einops
        "$envpy" -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Sa74ll/LocalModels-ACT-bimanual", allow_patterns=["submission/*"], local_dir="act", max_workers=4))'
        touch sim.ok
        ;;
    rbm)
        if [[ ! -d /tmp/staydone-rbm/.git ]]; then
            git init /tmp/staydone-rbm
            git -C /tmp/staydone-rbm remote add origin https://github.com/robometer/robometer.git
            git -C /tmp/staydone-rbm fetch --depth 1 origin 352d160389daa964788de1ec933d1925f3a6de4f
            git -C /tmp/staydone-rbm checkout --detach FETCH_HEAD
        fi
        cd /tmp/staydone-rbm
        uv sync --extra robometer --no-dev
        uv pip uninstall --python .venv/bin/python torchao
        checkpoint=$(.venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("robometer/Robometer-4B", revision="beef63bc914c5c189329d49c6d712d96d632aa34"))')
        working=/workspace/staydone-roboeval
        mkdir -p "$working/robometer-native"
        for file in "$checkpoint"/*; do
            name=${file##*/}
            if [[ "$name" == config.yaml ]]; then
                sed 's/use_unsloth: true/use_unsloth: false/' "$file" > "$working/robometer-native/config.yaml"
            else
                ln -sfn "$file" "$working/robometer-native/$name"
            fi
        done
        grep -q 'use_unsloth: false' "$working/robometer-native/config.yaml"
        touch "$working/rbm.ok"
        ;;
    *)
        echo "Choose sim or rbm" >&2
        exit 2
        ;;
esac
