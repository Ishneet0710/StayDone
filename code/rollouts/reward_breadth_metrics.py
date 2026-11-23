"""Coverage, within-task AUROC and within-instance pair accuracy of each reward on the fixed-horizon runs.
  python reward_breadth_metrics.py [model ...]     -> prints a table, writes data/checks/reward_breadth_metrics.json
Score per episode (panel headline): robometer_4b z(prog_last)+z(succ_last); topreward_32b z(s_top)+z(yn);
yesno_8b yn_logit; roboreward_4b exp_score; gvl_8b final (z within base task where components are summed).
Labels: success_at_end ('end') and success_once ('once') from the panel episode_log.
Within-task AUROC: success/failure pairs of the same LIBERO-10 base task (ties 1/2).
Pair accuracy: success/failure pairs among the 3 attempts of the SAME instance (ties 1/2)."""
import json, os, sys
import numpy as np
D = "/mnt/nas/ishneet/qplan/data"
RUNS = ["fastwam_heldout_fixedH", "pi05_heldout_fixedH", "fresh_fixedH", "pi05_fixedH"]
HEAD = {"robometer_4b": ["prog_last", "succ_last"], "topreward_32b": ["s_top", "yn"], "yesno_8b": ["yn_logit"],
        "roboreward_4b": ["exp_score"], "gvl_8b": ["final"]}
split = json.load(open(f"{D}/splits/liberoplus_split.json"))
base = {r["task_id"]: r["base"] for r in split["train"] + split["heldout"]}


def load(run, model):
    rows = []
    for k in range(3):
        f = f"{D}/rollouts/{run}/panel/trial{k}/episode_log.jsonl"
        if not os.path.exists(f):
            continue
        for l in open(f):
            e = json.loads(l)
            p = f"{D}/rollouts/{run}/reward_scores/trial{k}/{model}/jobs/full_{e['task_id']}.json"
            c = json.load(open(p))["comps"] if os.path.exists(p) else None
            rows.append(dict(tid=e["task_id"], trial=k, end=bool(e["success"]), once=bool(e.get("success_once", e["success"])),
                             c=None if c is None else [c.get(n, np.nan) for n in HEAD[model]]))
    return rows


def score(rows):
    ok = [r for r in rows if r["c"] is not None]
    M = np.array([r["c"] for r in ok], float)
    for j in range(M.shape[1]):
        M[np.isnan(M[:, j]), j] = np.nanmedian(M[:, j])
    b = np.array([base[r["tid"]] for r in ok])
    s = np.zeros(len(ok))
    for j in range(M.shape[1]):
        col = M[:, j] if M.shape[1] == 1 else None
        if col is None:
            col = np.zeros(len(ok))
            for t in np.unique(b):
                m = b == t; col[m] = (M[m, j] - M[m, j].mean()) / (M[m, j].std() + 1e-9)
        s += col
    for r, v in zip(ok, s):
        r["s"] = float(v)
    return ok


def pairs(ok, lab, group):
    num = den = 0.0; g = {}
    for r in ok:
        g.setdefault(group(r), []).append(r)
    for rs in g.values():
        P = [r["s"] for r in rs if r[lab]]; N = [r["s"] for r in rs if not r[lab]]
        for p in P:
            for n in N:
                den += 1; num += 1 if p > n else (0.5 if p == n else 0)
    return (num / den if den else float("nan")), int(den)


models = sys.argv[1:] or list(HEAD)
out = {}
print(f"{'model':14s} {'run':24s} {'cov':>9s} | AUROCwt end / once | pairacc end (n) / once (n)")
for m in models:
    for run in RUNS:
        rows = load(run, m)
        if not rows:
            continue
        ok = score(rows) if any(r["c"] is not None for r in rows) else []
        res = dict(coverage=f"{len(ok)}/{len(rows)}")
        if ok:
            for lab in ("end", "once"):
                res[f"auroc_{lab}"], _ = pairs(ok, lab, lambda r: base[r["tid"]])
                res[f"pair_{lab}"], res[f"npair_{lab}"] = pairs(ok, lab, lambda r: r["tid"])
            print(f"{m:14s} {run:24s} {res['coverage']:>9s} | {res['auroc_end']:.3f} / {res['auroc_once']:.3f} | "
                  f"{res['pair_end']:.3f} ({res['npair_end']}) / {res['pair_once']:.3f} ({res['npair_once']})")
        else:
            print(f"{m:14s} {run:24s} {res['coverage']:>9s} | not scored")
        out[f"{m}/{run}"] = res
os.makedirs(f"{D}/checks", exist_ok=True)
json.dump(out, open(f"{D}/checks/reward_breadth_metrics.json", "w"), indent=1)
