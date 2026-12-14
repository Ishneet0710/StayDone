"""Encode RoboEval's three verifier views as frozen DINOv2-B/14 tokens."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from transformers import Dinov2Model


CAMERAS = ("head", "left_wrist", "right_wrist")


@torch.inference_mode()
def encode_camera(model, frames, batch_size, mean, std):
    encoded = []
    for start in range(0, len(frames), batch_size):
        images = [Image.fromarray(frame.transpose(1, 2, 0)).resize((224, 224), Image.Resampling.BILINEAR)
                  for frame in frames[start:start + batch_size]]
        pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device=mean.device, dtype=mean.dtype)
        tokens = model(pixel_values=(pixels / 255 - mean) / std).last_hidden_state
        patches = tokens[:, 1:].transpose(1, 2).reshape(len(images), 768, 16, 16)
        pooled = F.avg_pool2d(patches, kernel_size=4).flatten(2).transpose(1, 2)
        encoded.append(torch.cat((tokens[:, :1], pooled), dim=1).cpu().numpy())
    return np.concatenate(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    paths = sorted(args.frames.glob("*.npz"))
    if not paths or args.batch_size < 1:
        raise ValueError("Expected recorded frames and a positive batch size")
    if not torch.cuda.is_available():
        raise RuntimeError("The RoboEval feature job requires a CUDA device")
    args.output.mkdir(parents=True, exist_ok=True)
    model = Dinov2Model.from_pretrained(args.checkpoint, local_files_only=True, dtype=torch.float16).cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float16, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float16, device="cuda").view(1, 3, 1, 1)
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            ticks = data["t"]
            if not len(ticks):
                raise ValueError(f"No frames in {path}")
            cameras = [encode_camera(model, data[view], args.batch_size, mean, std) for view in CAMERAS]
        tokens = np.concatenate(cameras, axis=1)
        if tokens.shape != (len(ticks), 51, 768) or not np.isfinite(tokens).all():
            raise RuntimeError(f"Unexpected feature values or shape {tokens.shape} in {path}")
        temporary = args.output / f"{path.stem}.part.npz"
        np.savez(temporary, idx=ticks, feat=tokens, cams=np.array(CAMERAS))
        temporary.replace(args.output / path.name)
        print(f"{path.stem}: {len(ticks)} checkpoints", flush=True)


if __name__ == "__main__":
    main()
