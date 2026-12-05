"""Add event-centred hold stops to saved RoboEval rollouts by replaying their actions (no policy).

Stops: fixed 50/75/100% of the deadline + first_success-10, first_success, first_success+10 and the last
successful step before the first undo (when present), all in 20 Hz control steps. Same protocol as
roboeval_collect.py: frames come from replaying the saved actions in the camera env (trace must match the
saved trace exactly); labels from replaying actions[:stop] in the camera-free env with fast=True (trace must
match), then 100 x step(None). Saved hold labels at the original stops that coincide are re-checked.
Usage: roboeval_replay_events.py --bundle act/submission --input DIR --output DIR --tasks T1 T2 ...
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from roboeval.challenge.submission import load_interface, make_env

p = argparse.ArgumentParser()
p.add_argument("--bundle", type=Path, required=True)
p.add_argument("--input", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--tasks", nargs="+", required=True)
args = p.parse_args()
interface = load_interface(args.bundle.resolve())
args.output.mkdir(parents=True, exist_ok=True)
variation = "PositionAndOrientation"
for task in args.tasks:
    env = make_env(task, variation, interface)
    hold_env = make_env(task, variation, replace(interface, cameras=()))
    for path in sorted(args.input.glob(f"{task}.*.npz")):
        dest = args.output / path.name
        if dest.exists():
            continue
        with np.load(path, allow_pickle=False) as d:
            old = json.loads(str(d["records"]))
            actions, saved_trace = d["actions"], d["trace"].astype(bool)
        seed, deadline = old[0]["seed"], old[0]["deadline"]
        old_hold = {r["step"]: bool(r["after_100_step_hold"]) for r in old}
        first = int(np.argmax(saved_trace)) + 1 if saved_trace.any() else None
        kinds = {}
        for s in (deadline // 2, 3 * deadline // 4, deadline):
            kinds.setdefault(s, []).append("fixed")
        undo = None
        if first is not None:
            for s, k in ((first - 10, "before_first_success_10"), (first, "first_success"), (first + 10, "after_first_success_10")):
                if 1 <= s <= deadline:
                    kinds.setdefault(s, []).append(k)
            lost = np.flatnonzero(~saved_trace[first - 1:])
            if lost.size:
                undo = first - 1 + int(lost[0])
                if undo >= 1:
                    kinds.setdefault(undo, []).append("before_first_undo")
        stops = sorted(kinds)
        capture = {int(i) for s in stops for i in np.rint(np.linspace(0, s, 8)).astype(int)}
        obs, _ = env.reset(seed=seed)
        frames, trace = {0: np.moveaxis(obs["rgb_head"], 0, -1).copy()}, []
        for step, action in enumerate(actions, start=1):
            obs, *_ = env.step(action)
            trace.append(bool(env.success))
            if step in capture:
                frames[step] = np.moveaxis(obs["rgb_head"], 0, -1).copy()
        if trace != saved_trace.tolist():
            print(json.dumps({"rollout": path.stem, "camera_replay_diverged_at": int(np.flatnonzero(np.array(trace) != saved_trace)[0]) + 1}), flush=True)
            continue
        records, clips, hold_traces = [], [], []
        for stop in stops:
            hold_env.reset(seed=seed)
            replay = []
            for action in actions[:stop]:
                hold_env.step(action, fast=True)
                replay.append(bool(hold_env.success))
            if replay != trace[:stop]:
                raise RuntimeError(f"replay labels diverged: {path.stem} {stop}")
            ht = []
            for _ in range(100):
                hold_env.step(None, fast=True)
                ht.append(bool(hold_env.success))
            if stop in old_hold and ht[-1] != old_hold[stop]:
                raise RuntimeError(f"{path.stem}: hold label at {stop} = {ht[-1]}, saved = {old_hold[stop]}")
            records.append(dict({k: old[0][k] for k in ("suite", "task", "task_id", "split", "attempt", "seed", "deadline", "instruction")},
                                step=stop, y=int(trace[stop - 1]), goal_holds=trace[stop - 1], after_100_step_hold=ht[-1],
                                previously_reached=any(trace[:stop - 1]), stop_kinds=kinds[stop]))
            clips.append(np.stack([frames[int(i)] for i in np.rint(np.linspace(0, stop, 8)).astype(int)]))
            hold_traces.append(ht)
        for r in records:
            r["hold_success"] = {str(x["step"]): int(x["after_100_step_hold"]) for x in records}
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, records=json.dumps(records), clips=np.stack(clips), actions=actions,
                                trace=np.array(trace, dtype=np.uint8), hold_traces=np.array(hold_traces, dtype=np.uint8))
        tmp.replace(dest)
        print(json.dumps({"rollout": path.stem, "stops": stops, "y": [r["y"] for r in records],
                          "hold": [int(r["after_100_step_hold"]) for r in records]}), flush=True)
    env.close()
    hold_env.close()
