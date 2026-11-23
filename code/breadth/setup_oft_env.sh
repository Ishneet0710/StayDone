set -x
export UV_CACHE_DIR=/mnt/nas/ishneet/uv-cache PIP_CACHE_DIR=/mnt/nas/ishneet/home-caches/pip
E=/mnt/nas/ishneet/envs/oft
uv venv --python 3.10 $E || exit 1
source $E/bin/activate
uv pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121 || exit 2
uv pip install "numpy<2" accelerate draccus==0.8.0 einops huggingface_hub json-numpy jsonlines matplotlib peft==0.11.1 protobuf rich sentencepiece==0.1.99 timm==0.9.10 tokenizers==0.19.1 tensorflow==2.15.0 diffusers==0.30.3 imageio uvicorn fastapi opencv-python-headless pillow websockets msgpack tqdm "git+https://github.com/moojink/transformers-openvla-oft.git" || exit 3
uv pip install --no-deps -e /mnt/nas/ishneet/qplan/third_party/openvla-oft
uv pip install --no-deps -e /mnt/nas/ishneet/qplan/third_party/openpi/packages/openpi-client
echo SETUP_DONE
