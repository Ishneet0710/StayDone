"""After each LoRA row's standard held-out eval: one fixed-horizon (700 steps, no success stop) held-out pass with per-step succ_trace
(run pi05_lora_<row>_fixedH), so success_once AND success_at_end are reported for every row. Rows are handled as their evals finish."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pi05_driver as D
pending = ["oracle", "robometer", "random"]; ports = {"oracle": 8211, "robometer": 8212, "random": 8213}
def rates(run):
    r = {}
    for f in (D.DATA / "rollouts" / run).glob("episodes_w*.jsonl"):
        for l in open(f): m = json.loads(l); r[m["task_id"]] = m
    return sum(m["success_at_end"] for m in r.values()), sum(m["success_once"] for m in r.values()), len(r)
while pending:
    for exp in list(pending):
        if D.n_done(f"pi05_eval_{exp}") < 347: continue
        pending.remove(exp); run = f"pi05_lora_{exp}_fixedH"
        D.serve_and_run([("rollout", run, "heldout", 5, "--trials 1 --trace_only", 347)], "pi05_libero_lora_qplan",
                        D.OP / f"checkpoints/pi05_libero_lora_qplan/{exp}/1499", ports[exp], tag=f"{exp} fixed-horizon eval")
        a, o, n = rates(run)
        open("/mnt/nas/ishneet/qplan/PI05_FEASIBILITY.md", "a").write(f"\n- Fixed-horizon (700 steps, no stop) held-out pass, LoRA {exp}: success_at_end {a}/{n}, success_once {o}/{n} (run {run}).\n")
    time.sleep(120)
