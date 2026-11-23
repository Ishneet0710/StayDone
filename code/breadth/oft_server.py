"""OpenVLA-OFT policy server (OFT venv). Reproduces run_libero_eval.py's prepare_observation/get_action/process_action
for ONE per-suite checkpoint.  python oft_server.py --suite libero_spatial --port 8300
Request: {suite, prompt, full_image(256 rot180), wrist_image(256 rot180), state(8)}; response: {actions: [8 x 7] env-ready}."""
import argparse, asyncio, os, sys, time, traceback
from dataclasses import dataclass
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/third_party/openvla-oft")
from experiments.robot.openvla_utils import (get_action_head, get_processor, get_proprio_projector, resize_image_for_policy)
from experiments.robot.robot_utils import (get_action, get_image_resize_size, get_model, invert_gripper_action,
                                           normalize_gripper_action, set_seed_everywhere)
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server


@dataclass
class Cfg:   # = GenerateConfig defaults of run_libero_eval.py
    model_family: str = "openvla"
    pretrained_checkpoint: str = ""
    use_l1_regression: bool = True
    use_diffusion: bool = False
    num_diffusion_steps_train: int = 50
    num_diffusion_steps_inference: int = 50
    use_film: bool = False
    num_images_in_input: int = 2
    use_proprio: bool = True
    center_crop: bool = True
    num_open_loop_steps: int = 8
    lora_rank: int = 32
    unnorm_key: str = ""
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    task_suite_name: str = "libero_spatial"
    seed: int = 7


ap = argparse.ArgumentParser()
ap.add_argument("--suite", required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--ckpt", default="")
a = ap.parse_args()
cfg = Cfg(task_suite_name=a.suite, pretrained_checkpoint=a.ckpt or f"/mnt/nas/ishneet/qplan/third_party/oft_ckpts/libero-{a.suite.replace('libero_', '')}")
set_seed_everywhere(cfg.seed)
model = get_model(cfg)
proprio_projector = get_proprio_projector(cfg, model.llm_dim, proprio_dim=8)
action_head = get_action_head(cfg, model.llm_dim)
processor = get_processor(cfg)
k = cfg.task_suite_name
if k not in model.norm_stats and f"{k}_no_noops" in model.norm_stats:
    k = f"{k}_no_noops"
assert k in model.norm_stats, (k, list(model.norm_stats))
cfg.unnorm_key = k
resize = get_image_resize_size(cfg)
print("OFT ready", cfg.pretrained_checkpoint, cfg.unnorm_key, resize, flush=True)


def infer(obs):
    assert obs["suite"] == a.suite, (obs["suite"], a.suite)
    o = {"full_image": resize_image_for_policy(obs["full_image"], resize), "wrist_image": resize_image_for_policy(obs["wrist_image"], resize),
         "state": obs["state"]}
    acts = get_action(cfg, model, o, obs["prompt"], processor=processor, action_head=action_head, proprio_projector=proprio_projector,
                      noisy_action_projector=None, use_film=cfg.use_film)
    out = []
    for x in acts:
        x = normalize_gripper_action(x, binarize=True)
        x = invert_gripper_action(x)
        out.append(np.asarray(x, np.float64))
    return {"actions": np.stack(out)}


async def handler(ws):
    packer = msgpack_numpy.Packer()
    await ws.send(packer.pack({"policy": "oft", "suite": a.suite}))
    while True:
        try:
            obs = msgpack_numpy.unpackb(await ws.recv())
            await ws.send(packer.pack(infer(obs)))
        except Exception as e:
            if type(e).__name__.startswith("ConnectionClosed"):
                break
            await ws.send(traceback.format_exc()); raise


async def main():
    async with _server.serve(handler, "0.0.0.0", a.port, compression=None, max_size=None) as s:
        await s.serve_forever()

asyncio.run(main())
