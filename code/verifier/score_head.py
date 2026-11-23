"""Score every stored frame of validation (train-side) and held-out episodes, both policies, with a trained head.
usage: python score_head.py fastwam_main [more models...] -> verifier/scores/<model>.json {run: {"t_k": {frame: p}}}"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from train_head import Head, load_feats

for name in sys.argv[1:]:
    ck = torch.load(V / "models" / f"{name}.pt"); m = Head().cuda(); m.load_state_dict(ck["state"]); m.eval()
    val = val_instances(); out = {}
    for pol in ("fastwam", "pi05"):
        for split in ("train", "heldout"):
            d = out.setdefault(RUNS[(pol, split)], {})
            for e in episodes(pol, split):
                if split == "train" and e["task_id"] not in val: continue
                pos, f = load_feats(e); idx = sorted(pos)
                with torch.no_grad():
                    p = torch.sigmoid(m(torch.tensor(f[[pos[i] for i in idx]]).cuda(), torch.full((len(idx),), e["base"]).cuda())).cpu().numpy()
                d[f"{e['task_id']}_{e['trial']}"] = {int(i): round(float(v), 5) for i, v in zip(idx, p)}
    (V / "scores").mkdir(exist_ok=True); json.dump(out, open(V / "scores" / f"{name}.json", "w"))
    print(name, {k: len(v) for k, v in out.items()}, flush=True)
