#!/bin/bash
R=/mnt/nas/ishneet/qplan/data/rollouts/pi05_probe
until [ $(ls $R/done | wc -l) -ge 100 ]; do sleep 30; done
sleep 20
source /mnt/nas/ishneet/qplan/env.sh >/dev/null
python /mnt/nas/ishneet/qplan/qplan_code/scripts/pi05_probe_summary.py > $R/summary.json
S=$(python3 -c "import json;print(open('$R/summary.json').read())")
python3 - <<P
import json
d=json.load(open("$R/summary.json")); f=d["first_action"]
open("/mnt/nas/ishneet/qplan/PI05_FEASIBILITY.md","a").write(f"""
## Candidate-diversity probe (same protocol as PARL_FEASIBILITY.md section 3)
Frozen pi0.5 (pi05_libero), the 100 held-out instances of parl_work/heldout100.json, standard rollout (executes the first draw, stops at success, 700 steps, clean prompt, init state 0), every 20 env steps (at a replan) N=8 extra chunks drawn with fresh noise, recorded not executed. {d['n_probes']} probes over {d['n_episodes']} episodes. Data: data/rollouts/pi05_probe/probes, summary.json.

| Policy and sampler | Action std across candidates (xyz+rot, env units) | std / (q99 - q01) | std / mean abs action | Gripper disagrees |
|---|---|---|---|---|
| OpenVLA-LIBERO-10, N=8 (PARL 3) | 0.0255 | 0.029 | 0.34 | 18.7% |
| FastWAM, 16 three-step candidates | 0.0042 | 0.0049 | 0.037 | 0.9% |
| pi0.5, first action of each chunk, N=8 | {f['std']:.4f} | {f['std_over_q_range']:.4f} | {f['std_over_mean_abs']:.3f} | {100*d['gripper_disagree_first_action']:.1f}% (sign of first action); {100*d['gripper_disagree_any_of_first5']:.1f}% (any of the 5 executed steps) |
| pi0.5, first 5 actions (executed part) | {d['first5_actions']['std']:.4f} | {d['first5_actions']['std_over_q_range']:.4f} | {d['first5_actions']['std_over_mean_abs']:.3f} | |
Note: pi0.5 gripper is continuous in [-1,1]; disagreement = candidates differing in sign. Candidates are continuous, so all 8 are distinct.
""")
P
echo probe summary written
