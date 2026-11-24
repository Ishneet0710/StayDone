"""Per-task (LIBERO-10 base task) table vs the abstract's baseline: timer + stronger zero-shot judge per policy (Fast-WAM: TOPReward yn; pi0.5: Robometer succ).
Test set 350 x 3, success after the 100-step hold, order-averaged over 6 attempt orders. Returned attempts and order weights come from
rr_jobs_<pol>.json (same controllers as the release-and-retract metric); Base = one attempt to the 520 cap, mean over the 3 attempts."""
import json, sys
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
HD = Q / "data/checks/fresh_hold"
AX = {r["task_id"]: r["axis"].replace("_", " ") for r in FRESH}; AXES = sorted(set(AX.values()))
JN = {"fastwam": "TOPReward yn", "pi05": "Robometer succ"}
res = {}
for pol in ("fastwam", "pi05"):
    J = json.loads((V / f"rr_jobs_{pol}.json").read_text()); inst = list(range(0)) or None
    H = lambda t, k: json.loads((HD / pol / (f"{t}.json" if k == 0 else f"{t}_t{k}.json")).read_text())
    per = {}
    for nm, hn in (("timer_judge", "pertask_T"), ("staydone", "staydone")):
        p = {}
        for key, w in J[nm]["weight"].items():
            t, k = map(int, key.split("_")); h = H(t, k)[hn]; assert h["stop"] == J[nm]["stops"][key]
            p[t] = p.get(t, 0) + w * bool(h["success_after_hold"])
        per[nm] = p
    inst = sorted({int(k.split("_")[0]) for k in J["staydone"]["weight"]}); assert len(inst) == J["staydone"]["n_inst"] == 350
    per["base"] = {t: np.mean([bool(H(t, k)["fixed520"]["success_after_hold"]) for k in range(3)]) for t in inst}
    for nm in ("timer_judge", "staydone"):
        for t in inst: per[nm].setdefault(t, 0.0)
    res[pol] = (per, inst)
out = ["Per-task table: test set 350 instances x 3 attempts, success after the 100-step hold (%), order-averaged.",
       "Columns per policy: Base (one attempt, 520 cap) | Timer + stronger zero-shot judge (Fast-WAM: TOPReward yn; pi0.5: Robometer succ) | StayDone | Δ (StayDone − timer+judge)",
       f"{'task':22s} | {'Fast-WAM: Base  Judge  StayDone  Δ':40s} | pi0.5: Base  Judge  StayDone  Δ"]
wins, worst = 0, (0, None)
def row(lab, sel):
    global wins, worst
    cells = []
    for pol in ("fastwam", "pi05"):
        per, inst = res[pol]; I = [i for i in inst if sel(i)]
        b, c, s = (100 * np.mean([per[n][i] for i in I]) for n in ("base", "timer_judge", "staydone"))
        cells.append(f"{b:6.2f} {c:6.2f} {s:6.2f} {s-c:+6.2f} (n={len(I)})")
        if lab in AXES:
            wins += s > c
            if s - c < worst[0]: worst = (s - c, f"{lab}, {pol}")
    out.append(f"{lab:22s} | " + " | ".join(cells))
AXES = [f"Task {b}" for b in range(10)]
for b in range(10): row(f"Task {b}", lambda i, b=b: BASE[i] == b)
row("Overall", lambda i: True)
row("Overall excl. base 5,6", lambda i: BASE[i] not in (5, 6))
out.append(f"StayDone improves over timer + stronger judge in {wins} of {2*len(AXES)} policy-task comparisons; largest decrease " +
           (f"{worst[0]:+.2f} ({worst[1]})" if worst[1] else "none"))
(V / "crossfit2" / "per_task_stronger.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))
