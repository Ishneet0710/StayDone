"""[pi0.5 copy of make_filters.py: RUN=pi05_fixedH, Robometer-4B only; identical score/retention logic]
Build the episode-keep lists for the reward-filtered fine-tuning rows from the fresh fixed-horizon rollouts.

Retention rule (revised 21 Nov after review R1): a FIXED budget independent of the labels: keep the top 50% of
episodes WITHIN EACH LIBERO-10 base task (round(n_task / 2)), so global score calibration cannot change the task mix.
Learned-reward rows rank by the reward's continuous headline episode score:
  robometer_4b   z(prog_last) + z(succ_last), z within base task (progress + success heads)
  topreward_32b  z(s_top) + z(yn), z within base task (panel headline)
  yesno_8b       continuous Yes-minus-No logit margin (yn_logit); the hard generated yes/no is a diagnostic only
Controls: oracle = all success_at_end episodes (natural size, the reference); unfiltered = all; random = random 50%
per base task (seed 0).
Writes data/rollouts/fresh_fixedH/filters/<row>.json ({episode key: true}) + filters/summary.json with, per row, the
kept count and its actual success fraction, and per reward the within-task AUROC (only within-task success/failure
pairs counted; ties count 1/2) against success_at_end.
"""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qplan.episodes import DATA_ROOT

RUN = DATA_ROOT / "rollouts" / "pi05_fixedH"
labels = json.loads((RUN / "oracle_labels.json").read_text())
keys = sorted(labels)
y = np.array([labels[k]["success_at_end"] for k in keys], int)
base = np.array([labels[k]["base"] for k in keys])
K = int(y.sum())
TASKS = np.unique(base)
HEAD = {"robometer_4b": ["prog_last", "succ_last"]}


def comps(model):
    rows = []
    for k in keys:
        L = labels[k]
        f = RUN / "reward_scores" / f"trial{L['trial']}" / model / "jobs" / f"full_{L['task_id']}.json"
        if not f.exists():
            return None
        c = json.loads(f.read_text())["comps"]
        rows.append([c.get(n, np.nan) for n in HEAD[model]])
    M = np.array(rows, float)
    for j in range(M.shape[1]):                      # impute unparsable outputs with the median (as the panel does)
        M[np.isnan(M[:, j]), j] = np.nanmedian(M[:, j])
    return M


def zin(x):
    out = np.zeros(len(x))
    for b in np.unique(base):
        m = base == b
        out[m] = (x[m] - x[m].mean()) / (x[m].std() + 1e-9)
    return out


def auroc(s):
    """within-task AUROC: P(score_success > score_failure) over success/failure pairs of the SAME base task."""
    s = np.asarray(s, float); num = den = 0.0
    for b in TASKS:
        m = base == b
        pos, neg = s[m & (y == 1)], s[m & (y == 0)]
        if len(pos) == 0 or len(neg) == 0:
            continue
        d = pos[:, None] - neg[None, :]
        num += (d > 0).sum() + 0.5 * (d == 0).sum(); den += d.size
    return float(num / den) if den else float("nan")


def top_half_per_task(s, rng=None):
    keep = []
    for b in TASKS:
        idx = np.where(base == b)[0]
        n = int(round(len(idx) / 2))
        if rng is not None:
            keep += sorted(rng.sample(list(idx), n))
        else:
            keep += list(idx[np.argsort(-s[idx], kind="stable")[:n]])
    return sorted(int(i) for i in keep)


out_dir = Path("/tmp/qplan_filters_dry") if "--dry" in sys.argv else RUN / "filters"; out_dir.mkdir(exist_ok=True)
summ = {"n_episodes": len(keys), "oracle_successes": K, "retention": "top 50% per base task", "rows": {}}
def write(name, keep, score=None, extra=None):
    keep = [keys[i] for i in keep]
    (out_dir / f"{name}.json").write_text(json.dumps({k: True for k in keep}))
    ns = int(sum(labels[k]["success_at_end"] for k in keep))
    summ["rows"][name] = dict(n_keep=len(keep), successes_in_keep=ns, success_fraction=ns / max(len(keep), 1),
                              within_task_auroc=auroc(score) if score is not None else None, **(extra or {}))

write("oracle", [i for i in range(len(keys)) if y[i]])
write("unfiltered", list(range(len(keys))))
write("random", top_half_per_task(None, random.Random(0)))
for m in HEAD:
    M = comps(m)
    if M is None:
        summ["rows"][m] = "not scored yet"; continue
    if m == "yesno_8b":
        s = M[:, 1]                                           # continuous Yes-No logit margin
        extra = {"hard_yes_rate": float(np.mean(M[:, 0] > 0.5)), "hard_yes_within_task_auroc": auroc(M[:, 0])}
    else:
        s = zin(M[:, 0]) + zin(M[:, 1]); extra = None
    write(m, top_half_per_task(s), s, extra)
    if m == "yesno_8b":   # [21 Nov lead] SOAR-style easiest-fix row: keep exactly the episodes the judge calls a success (natural size)
        write("yesno_hard", [i for i in range(len(keys)) if M[i, 0] > 0.5], M[:, 0])
(out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
