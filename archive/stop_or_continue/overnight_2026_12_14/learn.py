"""GPU comparison of current-frame and intervention labels on matched examples."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from verifier_head import Head
from holds import HERE, SOURCES, TARGETS, location
from roboeval_timing import write_json
from study import load_rows, points, standardize, split_masks

SEEDS = (0, 1, 2)


def features(rows, pts):
    dino = (HERE/"dino.id").read_text().strip()
    feats = []
    image_hashes = {}
    for row in rows:
        task, split, tag = row["task"], row["split"], row["tag"]
        source = location(task, split)
        folder = Path("runs")/("sd850-dino-"+dino)/"features" if split == "fresh" else source/"dino"
        with np.load(folder/(tag+".npz")) as f:
            ticks, tokens = f["idx"], f["feat"]
            if f["cams"].tolist() != ["head", "left_wrist", "right_wrist"]:
                raise ValueError(f"Wrong camera order {tag}")
        if not np.array_equal(ticks, np.arange(1,len(ticks)+1)*10):
            raise ValueError(f"Unaligned {tag}")
        # The original reset digest omits object state on four tasks. Check the
        # first actual multi-camera frame as an extra duplicate diagnostic.
        with np.load(source/"frames"/(tag+".npz")) as f:
            if not np.array_equal(f["t"], ticks):
                raise ValueError(tag)
            h = hashlib.sha256()
            for key in ["head", "left_wrist", "right_wrist"]:
                h.update(f[key][0].tobytes())
            image_hashes[tag] = h.hexdigest()
        for p in pts:
            if p["tag"] == tag:
                feats.append(tokens[p["frame"]//10-1])
    if len(feats) != len(pts) or len(image_hashes) != 240:
        raise ValueError("Feature counts")
    return np.stack(feats), image_hashes


class Net(nn.Module):
    def __init__(self, variant, m):
        super().__init__()
        self.head = Head(ntask=len(SOURCES) if variant == "indexed" else 1, ntok=51)
        self.motion = nn.Sequential(nn.Linear(m, 32), nn.GELU(), nn.Linear(32, 1)) if variant == "plus" else None

    def forward(self, tokens, task_id, commands):
        score = self.head(tokens, task_id)
        if self.motion is not None:
            score = score + self.motion(commands).squeeze(-1)
        return score


def fit(pts, tokens, exclude, out):
    train, cal, ev = split_masks(pts, exclude)
    train_idx = torch.tensor(np.flatnonzero(train), device="cuda")
    infer_idx = torch.tensor(np.flatnonzero(cal | ev), device="cuda")
    x, mu, sd = standardize(np.array([p["motor"] for p in pts]), train)
    cmd = torch.tensor(x, device="cuda", dtype=torch.float32)
    tasks = torch.tensor([list(SOURCES).index(p["task"]) for p in pts], device="cuda")
    result = dict(omit=exclude, train_tags=sorted({p["tag"] for p, use in zip(pts,train) if use}),
                  indices=infer_idx.tolist(), scores={})
    for variant in (("shared", "plus") if exclude else ("shared", "plus", "indexed")):
        ids = tasks if variant == "indexed" else torch.zeros_like(tasks)
        for label in ("now", "held"):
            y = torch.tensor([p[label] for p in pts], dtype=torch.float32, device="cuda")
            name = variant+"_"+label
            predictions = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                net = Net(variant, cmd.shape[1]).cuda()
                opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
                schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, epochs=30,
                                                               steps_per_epoch=(len(train_idx)+255)//256)
                for _ in range(30):
                    for idx in train_idx[torch.randperm(len(train_idx), device="cuda")].split(256):
                        opt.zero_grad(set_to_none=True)
                        loss = F.binary_cross_entropy_with_logits(net(tokens[idx], ids[idx], cmd[idx]), y[idx])
                        loss.backward()
                        opt.step()
                        schedule.step()
                net.eval()
                with torch.inference_mode():
                    logits = torch.cat([net(tokens[b], ids[b], cmd[b]) for b in infer_idx.split(256)])
                    if not torch.isfinite(logits).all():
                        raise ValueError("Invalid scores")
                    predictions.append(logits.tolist())
                torch.save({"model":net.state_dict(), "mean":mu.tolist(), "sd":sd.tolist()},
                           out/f"{exclude or 'all'}_{name}_{seed}.pt")
            result["scores"][name] = predictions
            print("Fitted", exclude, name, len(train_idx), len(infer_idx), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = load_rows()
    pts = list(points(rows))
    print("Validated branches", len(rows), len(pts), torch.cuda.get_device_name())
    feature_array, hashes = features(rows, pts)
    tokens = torch.from_numpy(feature_array).cuda()
    if tokens.shape != (len(pts),51,768) or not torch.isfinite(tokens).all():
        raise ValueError(tokens.shape)
    write_json(args.out/"examples.json", dict(points=pts, camera_hash=hashes))
    for exclude in [None, *TARGETS]:
        result = fit(pts, tokens, exclude, args.out)
        write_json(args.out/f"{exclude or 'all'}.json", result)
    print("peak CUDA bytes", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
