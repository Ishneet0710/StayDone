. /mnt/nas/ishneet/qplan/roboeval/rho/env.sh
cd $RHO; source venvs/rho/bin/activate
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf GIT_CONFIG_VALUE_0=git@github.com:
uv pip install -e src/rhobotics/rho_client && uv pip install -e "src/rhobotics[server]" || exit 1
uv pip install "backoff>=2.1.0" "diffusers==0.38.0" "dm_control==1.0.31" "h5py>=3.10.0" "hydra-core==1.3.*" "mojo @ git+https://github.com/helen9975/mojo.git" "mujoco==3.3.3" mujoco_utils "numba>=0.59.0" opencv-python-headless "pymunk==6.11.1" "pynput==1.7.7" pyquaternion "pyzmq>=26.2.1" pyyaml wget "zarr>=2.17.0" || exit 1
uv pip install --no-deps -e src/roboeval || exit 1
python -c "import roboeval; from roboeval.envs.lift_pot import LiftPotPositionAndOrientation; import torch; print('OK', torch.__version__, torch.cuda.is_available())"
