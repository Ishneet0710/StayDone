import json, sys
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from grid import logit_table, stop_time
J = []
for pol in ("fastwam", "pi05"):
    lg, tr = logit_table(pol, pol, "fresh")
    for k in tr:
        for cut in sorted({stop_time(pol, s, k, lg) for s in ("fixed520", "pertaskT", "verifier")}):
            J.append(dict(policy=pol, split="fresh", task_id=k[0], trial=k[1], cut=cut))
json.dump(J, open(V / "rbm_jobs_fresh.json", "w")); print("fresh robometer jobs", len(J))
