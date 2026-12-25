"""Frozen reward-model scores on identical causal eight-frame RoboEval clips."""
import argparse
from pathlib import Path
import time
import numpy as np

from holds import TARGETS, SOURCES, episodes, grid, location, plan
from roboeval_timing import TASKS, write_json

INSTRUCTIONS = {**{k: v[1] for k, v in TASKS.items()},
                "PickSingleBookFromTable": "Pick up the book from the table.",
                "StackSingleBookShelf": "Place the book on the bookshelf.",
                "RotateValve": "Rotate the valve.",
                "LiftPot": "Lift the pot with both grippers.",
                "PackBox": "Pack the objects into the box."}


def clip_at(frames, ticks, t):
    n = int(np.searchsorted(ticks, t, side="right"))
    if not n or ticks[n-1] != t:
        raise ValueError(f"Missing frame at {t}")
    idx = np.rint(np.linspace(0, n-1, 8)).astype(int)
    return np.ascontiguousarray(frames[idx].transpose(0, 2, 3, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("robometer", "topreward"))
    p.add_argument("shard", type=int)
    p.add_argument("shards", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    if args.model == "robometer":
        from score import Scorer
        judge = Scorer(str(args.checkpoint))
        def score(clip, prompt, key):
            return judge(clip, prompt, key)[0]
    else:
        from models import TopReward
        from PIL import Image
        judge = TopReward(str(args.checkpoint))
        def score(clip, prompt, key):
            return judge.yn([Image.fromarray(frame) for frame in clip], prompt)

    for split in ("calibration", "train", "fresh"):
        for task in (TARGETS if split == "fresh" else SOURCES):
            path = location(task, split)
            _, limit, timer = SOURCES[task]
            for ep in episodes(task, split)[args.shard::args.shards]:
                tag = ep["cont"]["tag"]
                with np.load(path / "trace" / (tag+".npz")) as f:
                    cmds = f["actions"][:limit, 12:14].astype(int).tolist()
                rules = plan(cmds, limit, timer)
                times = set(grid(limit, rules["guarded"]))
                if split == "fresh":
                    times.update(t//10*10 for t in (timer, rules["guarded"]))
                with np.load(path / "frames" / (tag+".npz")) as f:
                    frames, ticks = f["head"], f["t"]
                if not np.array_equal(ticks[ticks<=limit], np.arange(10, len(cmds)+1, 10)):
                    raise ValueError(f"Unexpected camera ticks {tag}")
                values = {}
                for t in sorted(times):
                    if t and t <= len(cmds):
                        clip = clip_at(frames, ticks, t)
                        before = time.perf_counter()
                        val = score(clip, INSTRUCTIONS[task], f"{tag}:{t}")
                        values[str(t)] = [float(val), time.perf_counter()-before]
                write_json(args.out/(tag+".json"), dict(tag=tag, split=split, model=args.model,
                                                       instruction=INSTRUCTIONS[task], scores=values))
                print(tag, len(values), flush=True)


if __name__ == "__main__":
    main()
