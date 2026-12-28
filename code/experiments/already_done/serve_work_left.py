"""Answers "is the task finished?" for running policies, with the models that train_work_left.py --before --save wrote.

Speaks the protocol of openpi's websocket policy server. A request holds two JPEG pictures (before, now), the instruction
and the test group of its task, so that every task is judged by the model that never trained on its family.
"""
import argparse
import asyncio
import logging
from pathlib import Path

from openpi_client import msgpack_numpy
from peft import PeftModel
import torch
import websockets.asyncio.server as ws

from train_work_left import GROUPS, Model


async def serve(model, port):
    async def handler(connection):
        packer = msgpack_numpy.Packer()
        await connection.send(packer.pack({}))
        async for message in connection:
            q = msgpack_numpy.unpackb(message)
            model.net.set_adapter(str(q["group"]))
            with torch.inference_mode():
                score = model([dict(before=bytes(q["before"]), image=bytes(q["now"]), instruction=q["instruction"])])
            await connection.send(packer.pack({"score": float(score[0])}))

    async with ws.serve(handler, "127.0.0.1", port, compression=None, max_size=None) as server:
        await server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--adapters", type=Path, required=True, help="Folder with all-0-0 to all-3-0")
    p.add_argument("--port", type=int, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    m = Model(a.checkpoint, False, True)
    m.net = PeftModel.from_pretrained(m.net, a.adapters / "all-0-0", adapter_name="0")
    for g in range(1, len(GROUPS)):
        m.net.load_adapter(a.adapters / f"all-{g}-0", adapter_name=str(g))
    m.net.eval()
    logging.info("Ready")
    asyncio.run(serve(m, a.port))
