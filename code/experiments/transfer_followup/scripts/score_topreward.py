"""TOPReward (Qwen3-VL-32B, official prompt) on the same 8-frame RGB prefixes Robometer sees.

Reuses the paper's implementation (StayDone code/reward_panel/models.py: TopReward, qwen_base.Qwen).
For each checkpoint writes yn = logp(Yes)-logp(No) on the clip (the readout the paper selected) and
margin = logp(True)-logp(False) (official TOPReward statement). Handles LIBERO jpeg-format rollouts
(frames decoded exactly as pilot/score.py does) and clip-format rollouts (RoboEval, RoboCasa).
Usage: score_topreward.py --input DIR --output DIR [--splits calibration test target] [--shard i --shards n]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve()
sys.path.insert(0, os.environ.get("REWARD_PANEL_DIR", str(HERE.parents[3] / "reward_panel")))  # repo code/reward_panel
sys.path.insert(0, str(HERE.parents[1] / "pilot"))
from models import TopReward  # noqa: E402
from score import decode_clip  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--input", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--model", default="Qwen/Qwen3-VL-32B-Instruct")
p.add_argument("--splits", nargs="+", default=["calibration", "test", "target"])
p.add_argument("--shard", type=int, default=0)
p.add_argument("--shards", type=int, default=1)
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
judge = TopReward(args.model)


def checkpoints(path):
    with np.load(path, allow_pickle=False) as data:
        if "records" in data.files:
            records = json.loads(str(data["records"]))
            for record, clip in zip(records, data["clips"]):
                yield record["split"], record["instruction"], record["step"], clip
        else:
            meta = json.loads(str(data["metadata"]))
            steps = data["frame_steps"]
            for step in sorted(meta["hold_success"], key=int):
                yield meta["split"], meta["instruction"], int(step), decode_clip(data, steps, int(step))


for path in sorted(args.input.glob("*.npz"))[args.shard::args.shards]:
    target = args.output / (path.stem + ".json")
    if target.exists():
        continue
    out = {}
    for split, instruction, step, clip in checkpoints(path):
        if split not in args.splits:
            break
        frames = [Image.fromarray(np.ascontiguousarray(f)) for f in clip]
        out[str(step)] = dict(yn=judge.yn(frames, instruction), margin=judge.margin(frames, instruction))
    if out:
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(target)
        print(path.stem, len(out), flush=True)
