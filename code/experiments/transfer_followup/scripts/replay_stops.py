"""Replay saved LIBERO rollouts and add event-centred hold stops (no policy needed).

For each source rollout (pilot/collect.py format, with saved `actions`):
  1. reset to the same initial state (suite init state[attempt], seed 7, 10 warm-up steps, as collect.py),
     replay the saved actions and require the per-step success trace to match the saved trace exactly;
  2. stops = fixed {260, 390, 520} + event stops: first_success-10, first_success, first_success+10,
     and just before the first undo (last successful step before the goal is first lost), when they exist;
  3. at every stop run the same 100-step hold as collect.hold_at (zero arm motion, keep the last gripper
     command) and require the old hold labels at 260/390/520 to be reproduced;
  4. save an RGB frame at every stop (plus the usual every-10-steps frames) and write a collect.py-format npz
     whose `hold_steps` / metadata hold_success keys are this rollout's own stops; `stop_kinds` records why.
Usage: replay_stops.py --input DIR [DIR...] --output DIR --split train --attempts 0-4 [--shard i --shards n]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B / "pilot"))
import collect  # noqa: E402  (reuses reset_and_warm, snapshot, restore, hold_at, pixels, task_split)

p = argparse.ArgumentParser()
p.add_argument("--input", type=Path, nargs="+", required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--split", default="train")
p.add_argument("--attempts", default="0-4", help="inclusive range a-b")
p.add_argument("--shard", type=int, default=0)
p.add_argument("--shards", type=int, default=1)
p.add_argument("--mimic-history", action="store_true",
               help="per task, replay attempts in order in one env and repeat collect.py's restore audit and fixed holds first")
p.add_argument("--on-diverge", choices=["raise", "skip"], default="raise")
p.add_argument("--write-attempts", default=None, help="inclusive range a-b to save; others are replayed for history only")
args = p.parse_args()
lo, hi = map(int, args.attempts.split("-"))
wlo, whi = map(int, args.write_attempts.split("-")) if args.write_attempts else (None, None)
args.output.mkdir(parents=True, exist_ok=True)

tasks = {(name, task_id): (suite, task) for name, split, suite, task_id, task in collect.task_split()}
sources = {}
for d in args.input:  # first directory wins for a given rollout id
    for path in sorted(d.glob("*.npz")):
        sources.setdefault(path.name, path)
jobs = []
for name, path in sorted(sources.items()):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
    if meta["split"] == args.split and lo <= meta["attempt"] <= hi:
        jobs.append(path)
if args.mimic_history:  # shard by task so each task's attempts run in order in one env
    task_keys = sorted({p.name.rsplit("_", 1)[0] for p in jobs})[args.shard::args.shards]
    jobs = [p for p in jobs if p.name.rsplit("_", 1)[0] in task_keys]
else:
    jobs = jobs[args.shard::args.shards]
import numpy.testing  # noqa: E402
print(f"{len(jobs)} rollouts in this shard", flush=True)

current_env = None
for path in jobs:
    target = args.output / path.name
    if target.exists() and not args.mimic_history:
        continue
    started = time.monotonic()
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        old_trace = data["trace"].astype(bool)
        actions = data["actions"]
        source_holds = [int(x) for x in data["hold_steps"]]
    key = (meta["suite"], meta["task_id"])
    suite, task = tasks[key]
    if current_env is None or current_env[0] != key:
        if current_env is not None:
            current_env[1].close()
        env, instruction = collect._get_libero_env(task, 256, 7)
        current_env = (key, env)
    env = current_env[1]
    horizon = len(actions)
    first = int(np.argmax(old_trace)) + 1 if old_trace.any() else None
    undo = None
    if first is not None:
        lost = np.flatnonzero(~old_trace[first - 1:])
        undo = first - 1 + int(lost[0]) if lost.size else None  # 1-indexed last successful step before loss
    kinds = {260: ["fixed"], 390: ["fixed"], 520: ["fixed"]}
    if first is not None:
        for s, kind in ((first - 10, "before_first_success_10"), (first, "first_success"),
                        (first + 10, "after_first_success_10")):
            if 1 <= s <= horizon:
                kinds.setdefault(s, []).append(kind)
        if undo is not None and undo >= 1:
            kinds.setdefault(undo, []).append("before_first_undo")
    stops = sorted(kinds)

    obs = collect.reset_and_warm(env, suite.get_task_init_states(meta["task_id"])[meta["attempt"]])
    trace, frames, frame_steps, snaps = [], [], [], {}
    previous = False
    for step in range(1, horizon + 1):
        obs, _, success, _ = env.step(actions[step - 1].tolist())
        success = bool(success)
        trace.append(success)
        if step in kinds or (args.mimic_history and step in source_holds):
            snaps[step] = collect.snapshot(env)
        if step == 391:
            next_physics = collect.physics_state(env)
        if step == 1 or step == horizon or step % 10 == 0 or success != previous or step in kinds:
            ok, jpeg = cv2.imencode(".jpg", collect.pixels(obs, "agentview_image")[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            assert ok
            frame_steps.append(step)
            frames.append(jpeg.reshape(-1))
        previous = success
    trace = np.array(trace)
    holds = {}
    if args.mimic_history:  # same post-rollout sequence as collect.episode: audit at 390, then holds 260/390/520
        collect.restore(env, snaps[390])
        env.step(actions[390].tolist())
        for s in source_holds:
            holds[str(s)] = collect.hold_at(env, snaps[s], actions[s - 1].tolist(), bool(trace[s - 1]), s)
    if not np.array_equal(trace, old_trace):
        bad = int(np.flatnonzero(trace != old_trace)[0]) + 1
        msg = f"{path.name}: replay trace diverges from saved trace at step {bad}"
        if args.on_diverge == "raise":
            raise RuntimeError(msg)
        print(json.dumps({"rollout": path.stem, "diverged_at": bad}), flush=True)
        continue
    if target.exists() or (wlo is not None and not wlo <= meta["attempt"] <= whi):
        print(json.dumps({"rollout": path.stem, "reproduced": True, "saved": False}), flush=True)
        continue
    holds = {**holds, **{str(s): collect.hold_at(env, snaps[s], actions[s - 1].tolist(), bool(trace[s - 1]), s) for s in stops if str(s) not in holds}}
    for s, old in meta["hold_success"].items():
        if bool(holds[s][-1]) != bool(old):
            raise RuntimeError(f"{path.name}: replayed hold label at {s} = {holds[s][-1]}, saved = {old}")
    new_meta = dict(meta, seconds=round(time.monotonic() - started, 2),
                    hold_success={str(s): bool(holds[str(s)][-1]) for s in stops},
                    hold_protocol="replay_saved_actions_v1", replayed_from=str(path),
                    stop_kinds={str(s): kinds[s] for s in stops}, first_success=first, last_success_before_undo=undo)
    offsets = np.cumsum([0] + [len(f) for f in frames], dtype=np.int32)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, metadata=json.dumps(new_meta), trace=trace.astype(np.uint8), frame_steps=np.array(frame_steps),
                 jpeg_offsets=offsets, jpeg=np.concatenate(frames), actions=actions,
                 hold_steps=np.array(stops, dtype=np.int16),
                 hold_traces=np.array([holds[str(s)] for s in stops], dtype=np.uint8))
    tmp.replace(target)
    print(json.dumps({"rollout": path.stem, "stops": stops, "kinds": new_meta["stop_kinds"],
                      "y": {str(s): int(trace[s - 1]) for s in stops}, "hold": new_meta["hold_success"],
                      "seconds": new_meta["seconds"]}), flush=True)
if current_env is not None:
    current_env[1].close()
