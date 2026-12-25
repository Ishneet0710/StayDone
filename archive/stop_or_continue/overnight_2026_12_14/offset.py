"""Post-hoc diagnostic. Freeze each omitted-task head and score each scene and its first frame."""
import argparse
from pathlib import Path
import json
import torch
import numpy as np
from learn import Net, SEEDS
from holds import location, TARGETS, HERE
from study import load_rows, points
from roboeval_timing import write_json


@torch.inference_mode()
def run(out):
    folder = Path("runs")/("sd850-learn-"+(HERE/"learn.id").read_text().strip())
    rows = load_rows()
    pts = list(points(rows))
    early, frames = {}, []
    dino = Path("runs")/("sd850-dino-"+(HERE/"dino.id").read_text().strip())/"features"
    for r in rows:
        data = dino if r["split"] == "fresh" else location(r["task"],r["split"])/"dino"
        with np.load(data/(r["tag"]+".npz")) as f:
            x, ticks = f["feat"], f["idx"]
        if ticks[0] != 10:
            raise ValueError(r["tag"])
        early[r["tag"]] = x[0]
        frames.extend(x[p["frame"]//10-1] for p in pts if p["tag"]==r["tag"])
    idx = [*early]
    tokens = torch.from_numpy(np.stack(frames+[early[k] for k in idx])).cuda()
    first = np.array([len(pts)+idx.index(p["tag"]) for p in pts])
    for omit in TARGETS:
        original = json.loads((folder/f"{omit}.json").read_text())
        outputs = {}
        for label in ("shared_now","shared_held"):
            logits = []
            for seed in SEEDS:
                obj = torch.load(folder/f"{omit}_{label}_{seed}.pt",map_location="cpu",weights_only=True)
                net = Net("shared",0)
                net.load_state_dict(obj["model"], strict=True)
                net.cuda().eval()
                scores = torch.cat([net(batch,torch.zeros(len(batch),device="cuda",dtype=torch.long),None)
                                    for batch in tokens.split(256)]).cpu().numpy()
                np.testing.assert_allclose(scores[original["indices"]], original["scores"][label][seed],
                                           rtol=.0001, atol=.0002)
                logits.append(scores)
            mean = np.mean(logits, axis=0, dtype=np.float64)
            outputs[label] = {"raw":mean[:len(pts)].tolist(), "early":mean[first].tolist()}
        write_json(out/(omit+".json"),outputs)
        print("Confirmed stored predictions and rescored",omit,len(pts),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
