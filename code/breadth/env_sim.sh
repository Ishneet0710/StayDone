# sim client env: standard LIBERO in the FastWAM venv (env.sh sets LIBERO_CONFIG_PATH -> /mnt/nas/ishneet/qplan/LIBERO)
source /mnt/nas/ishneet/qplan/env.sh
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd /mnt/nas/ishneet/qplan/breadth/code
