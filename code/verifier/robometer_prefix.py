"""Robometer-4B on video PREFIXES cut at a stop step tau: frames 0..tau (frame i = observation after i steps, so the current
observation at the stop is included), agentview, the panel's 16-frame uniform sampling, clean base-task instruction.
usage (robometer_env): CUDA_VISIBLE_DEVICES=g python robometer_prefix.py JOBS.json SHARD NSHARDS
jobs: [{policy, split, task_id, trial, cut}] -> verifier/robometer_prefix/<run>/task<t>_trial<k>_c<cut>.json {comps}"""
import json, os, sys, time
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, "/mnt/nas/ishneet/qplan/reward_panel/code")
from common import TASKS
import importlib.util as iu
sp = iu.spec_from_file_location("vcommon", "/mnt/nas/ishneet/qplan/verifier/common.py"); VC = iu.module_from_spec(sp); sp.loader.exec_module(VC)
jobs, sh, ns = json.load(open(sys.argv[1])), int(sys.argv[2]), int(sys.argv[3])
jobs = jobs[sh::ns]
from models import REG
S = REG["robometer_4b"](); vids = {}; cache = (None, None)
for j in jobs:
    run = VC.RUNS[(j["policy"], j["split"])]; od = VC.V / "robometer_prefix" / run; od.mkdir(parents=True, exist_ok=True)
    of = od / f"task{j['task_id']}_trial{j['trial']}_c{j['cut']}.json"
    if of.exists(): continue
    if run not in vids: vids[run] = VC.videos(run)
    v = vids[run].get((j["task_id"], j["trial"]))
    if v is None: continue
    if cache[0] != v:
        c = cv2.VideoCapture(v); fr = []
        while True:
            ok, im = c.read()
            if not ok: break
            fr.append(Image.fromarray(cv2.cvtColor(im[:, :256], cv2.COLOR_BGR2RGB)))
        cache = (v, fr)
    fr = cache[1][: j["cut"] + 1]; t0 = time.time()
    r = S.score(fr, None, TASKS[VC.BASE[j["task_id"]]], "full")
    json.dump(dict(comps=r["comps"], cut=j["cut"], secs=time.time() - t0), open(str(of) + ".tmp", "w")); os.rename(str(of) + ".tmp", of)
    print(of.name, f"{time.time()-t0:.1f}s", flush=True)
