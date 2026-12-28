"""Serves the public SmolVLA LIBERO checkpoint in place of π0.5, for the collectors in this folder.

Speaks the protocol of openpi's websocket policy server, so the collectors run unchanged. Needs lerobot 0.4.2, and
openpi-client on PYTHONPATH. The collectors run at most five actions per prediction. --actions 1 makes them predict after
every step, as in the public evaluation.
"""
import argparse
import asyncio
import logging

import numpy as np
from openpi_client import msgpack_numpy
import torch
import websockets.asyncio.server as ws
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


class Policy:
    def __init__(self, checkpoint, vlm, actions):
        self.actions = actions
        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.vlm_model_name, config.load_vlm_weights = vlm, False  # The checkpoint holds all weights.
        self.model = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True).to("cuda").eval()
        self.before, self.after = make_pre_post_processors(
            config, pretrained_path=checkpoint, preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": vlm}})

    @torch.inference_mode()
    def __call__(self, obs):
        def image(key):
            return torch.from_numpy(np.array(obs[key])).permute(2, 0, 1).float() / 255
        batch = self.before({"observation.images.image": image("observation/image"),
                             "observation.images.image2": image("observation/wrist_image"),
                             "observation.state": torch.from_numpy(np.array(obs["observation/state"], np.float32)),
                             "task": obs["prompt"]})
        actions = self.after(self.model.predict_action_chunk(batch))
        return {"actions": actions[0, :self.actions].float().cpu().numpy()}


async def serve(policy, port):
    async def handler(connection):
        packer = msgpack_numpy.Packer()
        await connection.send(packer.pack({}))
        async for message in connection:
            await connection.send(packer.pack(policy(msgpack_numpy.unpackb(message))))

    async with ws.serve(handler, "127.0.0.1", port, compression=None, max_size=None) as server:
        await server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vlm", required=True, help="Folder with the SmolVLM2-500M-Instruct configuration and tokenizer")
    p.add_argument("--actions", type=int, default=50, help="Actions returned for each prediction")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    loaded = Policy(a.checkpoint, a.vlm, a.actions)
    logging.info("Ready")
    asyncio.run(serve(loaded, a.port))
