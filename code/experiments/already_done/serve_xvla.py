"""Serves the public X-VLA LIBERO checkpoint (lerobot/xvla-libero) to the collectors in this folder.

Speaks the protocol of openpi's websocket policy server. X-VLA predicts 30 absolute gripper poses. The server runs the
first --actions of them and turns each into one ordinary controller step from the arm's current pose, so every request
returns one action. Needs lerobot 0.4.4, and openpi-client on PYTHONPATH. Extra keys in a request:
  fresh  forget the poses still waiting, because a new rollout starts
  probe  return the first ten movements of a new prediction, and leave the waiting poses alone
"""
import argparse
import asyncio
import collections
import logging

import numpy as np
from openpi_client import msgpack_numpy
import torch
import websockets.asyncio.server as ws
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from scipy.spatial.transform import Rotation as R

MEAN, STD = (torch.tensor(x).view(3, 1, 1) for x in ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
# Turns the gripper orientation in LIBERO's observation into the one of its controller, which X-VLA was trained on.
HAND_TO_CONTROLLER = R.from_euler("z", -90, degrees=True)


def matrix(six):
    a = six[:3] / np.linalg.norm(six[:3])
    b = six[3:] - a.dot(six[3:]) * a
    b /= np.linalg.norm(b)
    return R.from_matrix(np.stack([a, b, np.cross(a, b)], 1))


def step(pos, rot, target):
    """One controller step from a pose toward a predicted one."""
    turn = (matrix(target[3:9]) * rot.inv()).as_rotvec()
    grip = 1.0 if target[9] > 0.5 else -1.0
    return np.r_[np.clip((target[:3] - pos) / 0.05, -1, 1), np.clip(turn / 0.5, -1, 1), grip].astype(np.float32)


class Policy:
    def __init__(self, checkpoint, tokenizer):
        config = PreTrainedConfig.from_pretrained(checkpoint)
        self.model = XVLAPolicy.from_pretrained(checkpoint, config=config).to("cuda").eval()
        self.before, _ = make_pre_post_processors(
            config, pretrained_path=checkpoint, preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": tokenizer}})

    @torch.inference_mode()
    def predict(self, obs, pos, rot):
        def image(pixels):
            return (torch.from_numpy(np.array(pixels)).permute(2, 0, 1).float() / 255 - MEAN) / STD
        m = rot.as_matrix()
        half = np.r_[pos, m[:, 0], m[:, 1], 0]
        batch = self.before({"observation.images.image": image(obs["observation/image"]),
                             # X-VLA saw the wrist picture unturned; the collectors turn it by 180 degrees.
                             "observation.images.image2": image(np.array(obs["observation/wrist_image"])[::-1, ::-1].copy()),
                             "observation.state": torch.from_numpy(np.r_[half, np.zeros(10)].astype(np.float32)),
                             "task": obs["prompt"]})
        return self.model.predict_action_chunk(batch)[0].float().cpu().numpy()


async def serve(policy, port, count):
    async def handler(connection):
        packer, waiting = msgpack_numpy.Packer(), collections.deque()
        await connection.send(packer.pack({}))
        async for message in connection:
            obs = msgpack_numpy.unpackb(message)
            state = np.array(obs["observation/state"], np.float64)
            pos, rot = state[:3], R.from_rotvec(state[3:6]) * HAND_TO_CONTROLLER
            if obs.get("probe"):
                rows = []
                for target in policy.predict(obs, pos, rot)[:10]:
                    rows.append(step(pos, rot, target))
                    pos, rot = target[:3], matrix(target[3:9])
                actions = np.stack(rows)
            else:
                if obs.get("fresh"):
                    waiting.clear()
                if not waiting:
                    waiting.extend(policy.predict(obs, pos, rot)[:count])
                actions = step(pos, rot, waiting.popleft())[None]
            await connection.send(packer.pack({"actions": actions}))

    async with ws.serve(handler, "127.0.0.1", port, compression=None, max_size=None) as server:
        await server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True, help="Folder with the facebook/bart-large tokenizer")
    p.add_argument("--actions", type=int, default=10, help="Predicted poses to run before predicting again")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    loaded = Policy(a.checkpoint, a.tokenizer)
    logging.info("Ready")
    asyncio.run(serve(loaded, a.port, a.actions))
