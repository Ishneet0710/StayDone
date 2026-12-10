"""Score fixed simulator checkpoints with a frozen Robometer backbone."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from robometer.data.dataset_types import ProgressSample, Trajectory
from robometer.evals.eval_server import compute_batch_outputs
from robometer.utils.save import load_model_from_hf
from robometer.utils.setup_utils import setup_batch_collator


def candidate_frames(trace, steps, train):
    if not train:
        yield from ((n, "eval") for n in (260, 390, 520))
        return
    reached = np.flatnonzero(trace)
    first = int(reached[0]) + 1 if len(reached) else len(trace) + 1
    pre = steps[(steps < first) & (trace[steps - 1] == 0)]
    if len(pre):
        yield int(pre[-1]), "cut"
    if first <= len(trace):
        yield first, "cut"
    pos = steps[(steps >= first) & (trace[steps - 1] == 1)]
    post_neg = steps[(steps > first) & (trace[steps - 1] == 0)]
    if len(pos):
        yield int(pos[-1]), "continued"
    if len(post_neg):
        yield int(post_neg[-1]), "continued"
    elif len(pre):
        yield int(pre[-1]), "continued"


def decode_clip(data, steps, stop):
    n = int(np.searchsorted(steps, stop, side="right"))
    if n == 0 or steps[n - 1] != stop:
        raise ValueError(f"Frame at step {stop} missing")
    indices = np.rint(np.linspace(0, n - 1, 8)).astype(int)
    offsets = data["jpeg_offsets"]
    jpeg = data["jpeg"]
    return np.stack([
        cv2.cvtColor(cv2.imdecode(jpeg[offsets[i]:offsets[i + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for i in indices
    ])


class Scorer:
    def __init__(self, checkpoint):
        self.device = torch.device("cuda")
        exp, self.tokenizer, processor, self.model = load_model_from_hf(checkpoint, self.device)
        self.model.eval()
        self.collate = setup_batch_collator(processor, self.tokenizer, exp, is_eval=True)
        self.discrete = str(getattr(exp.loss, "progress_loss_type", "l2")).lower() == "discrete"
        self.bins = getattr(exp.loss, "progress_discrete_bins", None) or getattr(exp.model, "progress_discrete_bins", 10)
        self.features = []
        self.model.success_head.register_forward_pre_hook(self.save_features)

    def save_features(self, _, args):
        self.features.append(args[0].detach())

    @torch.inference_mode()
    def __call__(self, clip, instruction, identifier):
        traj = Trajectory(frames=clip, frames_shape=tuple(clip.shape), task=instruction, id=identifier,
                          metadata={"subsequence_length": len(clip)}, video_embeddings=None)
        inputs = self.collate([ProgressSample(trajectory=traj, sample_type="progress")])["progress_inputs"]
        inputs = {name: v.to(self.device) if hasattr(v, "to") else v for name, v in inputs.items()}
        self.features.clear()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = compute_batch_outputs(self.model, self.tokenizer, inputs, "progress", self.discrete, self.bins)
        scores = np.asarray(output["outputs_success"]["success_probs"], dtype=np.float32).reshape(-1)
        if len(self.features) != 1 or len(scores) != len(clip):
            raise RuntimeError(f"Unexpected RBM outputs: {len(self.features)} feature sets, {len(scores)} scores")
        features = self.features[0].reshape(-1, self.features[0].shape[-1])
        if len(features) != len(clip):
            raise RuntimeError(f"Unexpected number of RBM features: {len(features)}")
        return float(scores[-1]), features[-1].float().cpu().numpy()


def score_rollouts(args):
    args.output.mkdir(parents=True, exist_ok=True)
    ready = sorted(args.input.glob("*.npz"))
    sent = 0
    while True:
        for path in ready:
            if not (args.output / path.name).exists():
                yield path
                sent += 1
                if args.limit is not None and sent >= args.limit:
                    return
        if args.until_count is None or len(ready) >= args.until_count:
            return
        time.sleep(10)
        ready = sorted(args.input.glob("*.npz"))


def recorded_hold_stops(data, meta, rollout_path):
    labels_by_step = meta["hold_success"]
    expected = sorted(int(step) for step in labels_by_step)
    steps = np.asarray(data["hold_steps"]).tolist() if "hold_steps" in data else expected
    if not steps or steps != expected or any(step < 1 or str(step) not in labels_by_step for step in steps):
        raise RuntimeError(f"{rollout_path} has inconsistent replayed hold checkpoints")
    return steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", default="robometer/Robometer-4B")
    p.add_argument("--hold-checkpoints", action="store_true",
                   help="Score the recorded hold checkpoints in every split; use a new output directory")
    p.add_argument("--limit", type=int)
    p.add_argument("--until-count", type=int)
    args = p.parse_args()
    if args.hold_checkpoints:
        for previous in args.output.glob("*.npz"):
            with np.load(previous, allow_pickle=False) as saved:
                if any(r["variant"] != "hold" for r in json.loads(str(saved["rows"]))):
                    raise RuntimeError(f"{previous} is an old-format score file; use a new output directory")
    scorer = None
    for path in score_rollouts(args):
        if scorer is None:
            scorer = Scorer(args.checkpoint)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            trace, steps = data["trace"], data["frame_steps"]
            rows, features, cache = [], [], {}
            if args.hold_checkpoints:
                candidates = [(step, "hold") for step in recorded_hold_stops(data, meta, path)]
            else:
                candidates = candidate_frames(trace, steps, meta["split"] == "train")
            for step, variant in candidates:
                if step not in cache:
                    cache[step] = scorer(decode_clip(data, steps, step), meta["instruction"], f"{path.stem}:{step}")
                score, feature = cache[step]
                rows.append(dict(meta, step=step, variant=variant, y=int(trace[step - 1]),
                                 reached_before=bool(trace[:step - 1].any()), baseline=score))
                features.append(feature)
        target = args.output / path.name
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, rows=json.dumps(rows), features=np.stack(features))
        tmp.replace(target)
        print(f"{path.stem} {len(rows)} rows, {len(cache)} model calls", flush=True)


if __name__ == "__main__":
    main()
