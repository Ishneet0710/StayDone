export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HOME=/mnt/nas/ishneet/home-caches/hf
source /mnt/nas/ishneet/qplan/FastWAM/.venv/bin/activate
for s in spatial object goal 10; do
python - <<PY
from huggingface_hub import snapshot_download
print(snapshot_download("moojink/openvla-7b-oft-finetuned-libero-$s", local_dir="/mnt/nas/ishneet/qplan/third_party/oft_ckpts/libero-$s"))
PY
done
echo DL_DONE
