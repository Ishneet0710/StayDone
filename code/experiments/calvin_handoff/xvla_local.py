"""In-process X-VLA inference for an allocated CALVIN compute node."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

if __package__:
    from .pilot import CHUNK_SIZE
else:
    from pilot import CHUNK_SIZE


def initial_proprio(obs):
    q = obs["robot_obs"]
    orientation = Rotation.from_euler("xyz", q[3:6]).as_matrix()[:, :2].ravel()
    return np.r_[q[:3], orientation, float(q[-1] > 0), np.zeros(10)]


def control(row):
    a, b = row[3:9:2], row[4:9:2]
    u = a / np.linalg.norm(a)
    v = b - np.dot(u, b) * u
    v /= np.linalg.norm(v)
    quat = Rotation.from_matrix(np.column_stack((u, v, np.cross(u, v)))).as_quat()
    return row[:3].copy(), quat, 1 if row[9] < .8 else -1


class Policy:
    def __init__(self, root, device="cpu", threads=4):
        from models.modeling_xvla import XVLA
        from models.processing_xvla import XVLAProcessor
        torch.set_num_threads(threads)
        self.device = "cpu" if device == "cpu16" else device
        # X-VLA's own server runs in full precision. Keep half precision for the CPU memory check only.
        self.dtype = torch.float16 if device == "cpu16" else torch.float32
        weights = str(Path(root).resolve() / "weights")
        self.processor = XVLAProcessor.from_pretrained(weights, local_files_only=True)
        self.model = XVLA.from_pretrained(weights, local_files_only=True,
                                         torch_dtype=self.dtype,
                                         low_cpu_mem_usage=True).eval().to(self.dtype).to(self.device)

    @torch.inference_mode()
    def query(self, obs, proprio, text, seed):
        images = [Image.fromarray(obs["rgb_obs"][k].astype(np.uint8))
                  for k in ("rgb_static", "rgb_gripper")]
        inputs = self.processor(images, text)
        inputs = {key: value.to(device=self.device, dtype=self.dtype
                  if value.is_floating_point() else value.dtype) for key, value in inputs.items()}
        torch.manual_seed(seed)
        actions = self.model.generate_actions(
            **inputs, proprio=torch.tensor(proprio[None], dtype=self.dtype, device=self.device),
            domain_id=torch.tensor([2], device=self.device), steps=10)
        queue = actions[0, :CHUNK_SIZE, :10].cpu().double().numpy()
        if queue.shape != (CHUNK_SIZE, 10) or not np.isfinite(queue).all():
            raise ValueError("invalid action plan")
        return queue
