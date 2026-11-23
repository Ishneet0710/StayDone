"""Per-instance gains/losses vs the first frozen pi0.5 held-out run, for every finished eval run (347 instances, success_at_end)."""
import glob, json, os
D = "/mnt/nas/ishneet/qplan/data/rollouts"
def load(run):
    r = {}
    for f in glob.glob(f"{D}/{run}/episodes_w*.jsonl"):
        for l in open(f):
            m = json.loads(l); r[m["task_id"]] = m["success_at_end"]
    return r
base = load("pi05_eval_frozen"); txt = "\n## Held-out per-instance flips vs the first frozen run (347 instances)\n| run | successes | gains (fail->succ) | losses (succ->fail) | net |\n|---|---|---|---|---|\n"
txt += f"| frozen run 1 | {sum(base.values())}/347 | - | - | - |\n"
for run, nm in [("pi05_eval_frozen2", "frozen run 2 (noise level)"), ("pi05_eval_oracle", "LoRA oracle (1500 steps)"), ("pi05_eval_robometer", "LoRA Robometer (1500 steps)")]:
    r = load(run)
    if len(r) < 347: continue
    g = sum(1 for k in base if r[k] and not base[k]); l = sum(1 for k in base if base[k] and not r[k])
    txt += f"| {nm} | {sum(r.values())}/347 | {g} | {l} | {g-l:+d} |\n"
print(txt); open("/mnt/nas/ishneet/qplan/PI05_FEASIBILITY.md", "a").write(txt)
