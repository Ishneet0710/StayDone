"""Retry table on the 3 fixed-horizon trials per training instance (pi0.5): single attempt / random pick / Robometer pick / oracle best-of-3."""
import json, random, numpy as np
from collections import defaultdict
RUN = "/mnt/nas/ishneet/qplan/data/rollouts/pi05_fixedH"
L = json.load(open(f"{RUN}/oracle_labels.json")); keys = sorted(L)
M = []
for k in keys:
    c = json.load(open(f"{RUN}/reward_scores/trial{L[k]['trial']}/robometer_4b/jobs/full_{L[k]['task_id']}.json"))["comps"]
    M.append([c["prog_last"], c["succ_last"]])
M = np.array(M); base = np.array([L[k]["base"] for k in keys])
z = np.zeros(len(keys))
for j in range(2):
    for b in np.unique(base):
        m = base == b; z[m] += (M[m, j] - M[m, j].mean()) / (M[m, j].std() + 1e-9)
by = defaultdict(list)
for i, k in enumerate(keys): by[L[k]["task_id"]].append(i)
rng = random.Random(0); out = {}
for lab in ("success_at_end", "success_once"):
    y = np.array([L[k][lab] for k in keys], float)
    out[lab] = dict(single_attempt=100 * y.mean(),
                    random_pick=100 * np.mean([y[rng.choice(v)] for v in by.values()]),
                    robometer_pick=100 * np.mean([y[v[int(np.argmax(z[v]))]] for v in by.values()]),
                    oracle_best_of_3=100 * np.mean([y[v].max() for v in by.values()]))
    out[lab]["n_instances"] = len(by); out[lab]["mean_attempts"] = float(np.mean([len(v) for v in by.values()]))
print(json.dumps(out, indent=1))
txt = "\n## Retry table (pi0.5, 3 fixed-horizon trials per training instance, 353 instances; %)\n| label | single attempt | random pick of 3 | Robometer pick | oracle best-of-3 |\n|---|---|---|---|---|\n"
for lab, r in out.items():
    txt += f"| {lab} | {r['single_attempt']:.1f} | {r['random_pick']:.1f} | {r['robometer_pick']:.1f} | {r['oracle_best_of_3']:.1f} |\n"
txt += "| FastWAM, success_at_end (reference) | 51.7 | 50.9 | 56.4 | 66.6 |\n"
open("/mnt/nas/ishneet/qplan/PI05_FEASIBILITY.md", "a").write(txt)
