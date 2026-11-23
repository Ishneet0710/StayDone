"""Compute (once) the frozen DINOv2 tokens of every episode under the given roots -> data/features/<key>.dino.npz.

  CUDA_VISIBLE_DEVICES=<g> python scripts/encode_features.py data/demos/libero10 data/rollouts/<run> ...
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qplan.episodes import feature_path, list_episodes, load_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    from qplan.features import DinoEncoder
    enc = DinoEncoder()
    n_done = n_skip = 0
    t0 = time.time()
    for root in args.roots:
        for p in list_episodes(root):
            fp = feature_path(p)
            if fp.exists() and not args.overwrite:
                n_skip += 1
                continue
            arr, meta = load_episode(p)
            tok = enc.encode(arr["img_primary"], arr["img_wrist"]).cpu().numpy().astype(np.float16)
            assert np.isfinite(tok).all(), p
            fp.parent.mkdir(parents=True, exist_ok=True)
            tmp = fp.with_name(f".{fp.name}.tmp.npz")
            np.savez(tmp, tokens=tok)
            tmp.replace(fp)
            n_done += 1
            if n_done % 50 == 0:
                print(f"encoded {n_done} episodes ({time.time() - t0:.0f}s)", flush=True)
    print(f"done: encoded {n_done}, skipped {n_skip} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
