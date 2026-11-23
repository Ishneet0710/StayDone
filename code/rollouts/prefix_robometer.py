"""Prefix scoring with Robometer-4B (for offline stop/retry rules): for every episode video, score the prefix ending at
t = 50, 100, ..., 700 env steps using ONLY frames [0, t) (no future frames), with the panel's own 16-frame uniform
sampling inside the prefix. Uses reward_panel/code (models.Robometer, common.load_frames: agentview = left half,
clean base-task instruction). Run in the robometer env:
  source reward_panel/env.sh; source robometer_env/bin/activate
  CUDA_VISIBLE_DEVICES=g python prefix_robometer.py RUN SHARD NSHARDS
Output: data/rollouts/RUN/prefix_scores/robometer_4b/trial{k}_task{id}.json
  {"t": [...], "prog_last": [...], "succ_last": [...], "succ_max": [...], "prog": [[...]], "succ": [[...]]}
Resumable; episodes sharded by index.
"""
import json, os, sys, time
sys.path.insert(0, "/mnt/nas/ishneet/qplan/reward_panel/code")
import common as C

RUN, SH, NS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ROOT = f"/mnt/nas/ishneet/qplan/data/rollouts/{RUN}"
OUT = f"{ROOT}/prefix_scores/robometer_4b"; os.makedirs(OUT, exist_ok=True)
STEPS = list(range(50, 701, 50))
jobs = []
for k in range(3):
    C.BASE = f"{ROOT}/panel/trial{k}"
    if not os.path.exists(C.BASE + "/episode_log.jsonl"):
        continue
    for e in C.episodes():
        jobs.append((k, e))
jobs = [j for i, j in enumerate(jobs) if i % NS == SH]
todo = [(k, e) for k, e in jobs if not os.path.exists(f"{OUT}/trial{k}_task{e['id']}.json")]
print(RUN, "shard", SH, "todo", len(todo), "of", len(jobs), flush=True)
if not todo:
    sys.exit(0)
from models import REG
S = REG["robometer_4b"]()
for k, e in todo:
    t0 = time.time()
    C.BASE = f"{ROOT}/panel/trial{k}"
    fr = C.load_frames(e["file"])
    r = {"t": [], "prog_last": [], "succ_last": [], "succ_max": [], "prog": [], "succ": [], "n_frames": len(fr)}
    for t in STEPS:
        if t > len(fr):
            break
        s = S.score(fr[:t], None, e["instr"], "full")
        r["t"].append(t)
        for c in ("prog_last", "succ_last", "succ_max"):
            r[c].append(s["comps"][c])
        r["prog"].append(s["prog"]); r["succ"].append(s["succ"])
    tmp = f"{OUT}/.trial{k}_task{e['id']}.json.tmp"
    json.dump(r, open(tmp, "w")); os.rename(tmp, f"{OUT}/trial{k}_task{e['id']}.json")
    print(f"trial{k} task{e['id']} {time.time()-t0:.1f}s", flush=True)
