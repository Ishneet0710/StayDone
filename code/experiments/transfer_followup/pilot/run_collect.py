"""Run collect.py on clusters where CUDA_VISIBLE_DEVICES holds a GPU UUID.

robosuite 1.4.1 parses that variable as integers and crashes on a UUID. MuJoCo's own EGL helper opens the first
device the job may use, so robosuite is pointed at it. The variable itself is left as the scheduler set it.
Takes the same arguments as collect.py.
"""
from pathlib import Path
import runpy
import sys

import mujoco.egl
from robosuite.renderers.context import egl_context


def use_mujoco_device_selection():
    egl_context.create_initialized_egl_device_display = (
        lambda device_id=0: mujoco.egl.create_initialized_egl_device_display())


if __name__ == "__main__":
    use_mujoco_device_selection()
    script = str(Path(__file__).with_name("collect.py"))
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")
