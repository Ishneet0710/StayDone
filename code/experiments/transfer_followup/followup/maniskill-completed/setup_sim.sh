#!/bin/bash
set -euo pipefail
apt-get update -qq
apt-get install -y -qq libvulkan1 vulkan-tools libgl1 libegl1 libglib2.0-0t64 libsm6 libxext6
python -m venv --system-site-packages /tmp/maniskill-env
/tmp/maniskill-env/bin/python -m pip install --quiet mani_skill==3.0.1 numpy==1.26.4 scipy==1.14.1
/tmp/maniskill-env/bin/python -m pip show mani_skill sapien mplib | sed -n '/^Name:/p; /^Version:/p'
touch sim.ok
