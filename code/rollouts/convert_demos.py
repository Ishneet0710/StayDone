"""Convert FastWAM's LIBERO-10 training demos (HF yuanty/LIBERO-fastwam, lerobot_v30/libero_10_no_noops_lerobot)
into the shared episode format: one record every STRIDE=10 steps, chunk = the next H=32 demo actions (env space).

  python scripts/convert_demos.py [--src DIR] [--out DIR] [--holdout_every 10]

Every `holdout_every`-th episode (by episode_index) is marked meta.split="val" (held out from Q training).
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qplan.episodes import (CHUNK_H, DATA_ROOT, STRIDE, center_crop_resize, demo_gripper_to_env, pad_chunk,
                            save_episode)

CAMS = {"img_primary": "observation.images.image", "img_wrist": "observation.images.wrist_image"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DATA_ROOT / "demos_dl/lerobot_v30/libero_10_no_noops_lerobot"))
    ap.add_argument("--out", default=str(DATA_ROOT / "demos/libero10"))
    ap.add_argument("--holdout_every", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="convert only the first k episodes (debug)")
    args = ap.parse_args()
    src = Path(args.src)

    info = pd.read_json(src / "meta/info.json", typ="series")
    fps = int(info["fps"])
    data = pd.read_parquet(src / "data/chunk-000/file-000.parquet")
    eps = pd.read_parquet(src / "meta/episodes/chunk-000/file-000.parquet")
    if args.limit:
        eps = eps.iloc[: args.limit]
    assert len(list((src / "data").rglob("*.parquet"))) == 1, "expected a single data parquet"

    # per episode: steps, actions, records
    plan = {}
    for _, e in eps.iterrows():
        ei = int(e["episode_index"])
        lo, hi = int(e["dataset_from_index"]), int(e["dataset_to_index"])
        rows = data.iloc[lo:hi]
        assert (rows["episode_index"].values == ei).all()
        assert (rows["frame_index"].values == np.arange(hi - lo)).all()
        T = hi - lo
        assert int(e["length"]) == T
        act = np.stack(rows["action"].values).astype(np.float32)
        assert set(np.unique(act[:, 6]).tolist()) <= {0.0, 1.0}, "unexpected demo gripper values"
        act[:, 6] = demo_gripper_to_env(act[:, 6])
        t = np.arange(0, T, STRIDE, dtype=np.int32)
        frame_src = {}
        for name, key in CAMS.items():
            f_from = float(e[f"videos/{key}/from_timestamp"]) * fps
            f_to = float(e[f"videos/{key}/to_timestamp"]) * fps
            assert abs(f_from - round(f_from)) < 1e-3 and abs(round(f_to) - round(f_from) - T) <= 0, (ei, f_from, f_to, T)
            vfile = src / f"videos/{key}/chunk-{int(e[f'videos/{key}/chunk_index']):03d}/file-{int(e[f'videos/{key}/file_index']):03d}.mp4"
            frame_src[name] = (vfile, int(round(f_from)))
        plan[ei] = dict(T=T, act=act, t=t, frame_src=frame_src, task=str(e["tasks"][0]),
                        proprio=np.stack(rows["observation.state"].values).astype(np.float32)[t],
                        task_index=int(rows["task_index"].values[0]))

    # decode each video file once, keep only the needed frames
    imgs = {ei: {name: [None] * len(p["t"]) for name in CAMS} for ei, p in plan.items()}
    need = defaultdict(dict)  # vfile -> {global_frame: [(ei, name, j)]}
    for ei, p in plan.items():
        for name, (vfile, f0) in p["frame_src"].items():
            for j, tj in enumerate(p["t"]):
                need[vfile].setdefault(f0 + int(tj), []).append((ei, name, j))
    for vfile, wanted in sorted(need.items()):
        t0 = time.time()
        last = max(wanted)
        with av.open(str(vfile)) as c:
            for i, frame in enumerate(c.decode(video=0)):
                if i in wanted:
                    arr = center_crop_resize(frame.to_ndarray(format="rgb24"))
                    for ei, name, j in wanted[i]:
                        imgs[ei][name][j] = arr
                if i >= last:
                    break
        print(f"decoded {vfile.name} ({vfile.parent.parent.name}) up to frame {last} in {time.time() - t0:.1f}s", flush=True)

    out = Path(args.out)
    for ei, p in plan.items():
        J = len(p["t"])
        for name in CAMS:
            assert all(x is not None for x in imgs[ei][name]), (ei, name)
        chunk = np.stack([pad_chunk(p["act"], int(tj), CHUNK_H) for tj in p["t"]])
        meta = dict(source="demo", suite="libero_10", instruction=p["task"], demo_episode=ei,
                    demo_task_index=p["task_index"], success=True, T=p["T"], J=J, H=CHUNK_H, stride=STRIDE,
                    split="val" if (args.holdout_every and ei % args.holdout_every == 0) else "train",
                    chunk_pad="zero-delta, last gripper")
        save_episode(out / f"ep{ei:03d}.npz", dict(
            img_primary=np.stack(imgs[ei]["img_primary"]), img_wrist=np.stack(imgs[ei]["img_wrist"]),
            proprio=p["proprio"], t=p["t"], chunk=chunk, actions_exec=p["act"]), meta)
    print(f"wrote {len(plan)} episodes to {out}")


if __name__ == "__main__":
    main()
