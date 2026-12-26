"""Round 2 of the unseen-task test: 40 LIBERO tasks, leaving out one family of similar tasks at a time.

Differences from unseen_tasks.py, fixed before any round 2 score was read:
- Tasks with nearly the same goal are left out together, so a "new" task has no close copy in training.
- The timer is a fraction of each suite's time limit.
- Timer, judge and models use one tuning rule: the earliest setting within half a point of the best on other families.
- after_hold_switch also trains on rollouts that change instruction after success. They are never used for tuning or
  testing, and are dropped when their second task belongs to a left-out family.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from unseen_tasks import fit, first_pass, outcome, task_mean

LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
FAMILIES = {
    "bowl on plate": ["libero_goal/08"] + [f"libero_spatial/{i:02d}" for i in range(10)],
    "in the basket": ["libero_10/00", "libero_10/01", "libero_10/07"] + [f"libero_object/{i:02d}" for i in range(10)],
    "drawer": ["libero_goal/00", "libero_goal/03", "libero_10/03"],
    "stove on, moka pot": ["libero_goal/07", "libero_10/02", "libero_10/08"],
    "on top of cabinet": ["libero_goal/02", "libero_goal/04"],
    "mug on plate": ["libero_10/04", "libero_10/06"],
    "bowl on stove": ["libero_goal/01"],
    "push plate": ["libero_goal/05"],
    "cheese in bowl": ["libero_goal/06"],
    "bottle on rack": ["libero_goal/09"],
    "book in caddy": ["libero_10/05"],
    "mug in microwave": ["libero_10/09"],
}
FAMILY = {task: name for name, tasks in FAMILIES.items() for task in tasks}
MODELS = {"current_state": ("now", False), "after_hold": ("held", False), "after_hold_switch": ("held", True)}
SLACK = 0.005


def load(labels, scores, dtype=np.float32):
    rows = []
    for name, r in sorted(json.loads(labels.read_text()).items()):
        with np.load(scores / f"{name}.npz", allow_pickle=False) as data:
            records, x = json.loads(str(data["records"])), data["features"].astype(dtype)
        if [q["step"] for q in records] != r["steps"]:
            raise ValueError(f"Stops differ for {name}")
        rows.append(dict(name=name, task=r["task"], switch=r.get("switch_task"), steps=np.array(r["steps"]),
                         now=np.array(r["now"]), held=np.array(r["held"]), judge=np.array([q["baseline"] for q in records]),
                         x=x / np.linalg.norm(x, axis=1, keepdims=True)))
    return rows


def training_rows(rows, left_out, switched):
    """Rows whose task, and second task if any, are outside the left-out families."""
    return [r for r in rows if FAMILY[r["task"]] not in left_out
            and (r["switch"] is None or switched and FAMILY[r["switch"]] not in left_out)]


def earliest_good(choices, held, tasks):
    """choices has one row of chosen checks per setting. Returns the index of the setting to use."""
    value = np.array([task_mean(outcome(held, c), tasks) for c in choices])
    good = np.flatnonzero(value >= value.max() - SLACK)
    return int(good[np.argmin([task_mean(choices[i].astype(float), tasks) for i in good])])


def tune(score, held, tasks):
    grid = np.unique(np.quantile(score, np.linspace(0, 1, 101)))
    return grid[earliest_good([first_pass(score, g) for g in grid], held, tasks)]


def timer_choices(tasks, steps):
    limit = np.array([LIMITS[t.split("/")[0]] for t in tasks])
    return [np.abs(steps[None] - f * limit[:, None]).argmin(1) for f in np.arange(0.2, 1.8, 0.05)]


def predict(rows, dense, left_out, model):
    target, switched = MODELS[model]
    fitted = fit(training_rows(rows, left_out, switched), target)
    return {f: np.stack([fitted.predict_proba(r["x"])[:, 1] for r in dense if FAMILY[r["task"]] == f]) for f in left_out}


def undone(held):
    return ~held & (np.cumsum(held, 1) > 0)


def ranking(score, held):
    """Chance that a held check scores above one not finished yet, and above an undone one."""
    from sklearn.metrics import roc_auc_score
    late = undone(held)
    out = {}
    for name, bad in (("not_finished_yet", ~held & ~late), ("undone", late)):
        keep = held | bad
        out[name] = float(roc_auc_score(held[keep], score[keep])) if bad.any() and held.any() else None
    return out


def evaluate(rows, jobs=1):
    from joblib import Parallel, delayed

    dense = [r for r in rows if r["switch"] is None]
    tasks, held = np.array([r["task"] for r in dense]), np.stack([r["held"] for r in dense])
    now, judge, steps = np.stack([r["now"] for r in dense]), np.stack([r["judge"] for r in dense]), dense[0]["steps"]
    fam = np.array([FAMILY[t] for t in tasks])
    families = np.unique(fam)
    models = [m for m in MODELS if not MODELS[m][1] or len(dense) < len(rows)]
    # A model that skipped families a and b serves twice: to tune for a with scores on b, and the other way round.
    todo = [(m, out) for m in models for out in [(f,) for f in families] + list(combinations(families, 2))]
    done = dict(zip(todo, Parallel(n_jobs=jobs, prefer="threads")(delayed(predict)(rows, dense, out, m) for m, out in todo)))
    choice = {k: np.zeros(len(dense), int) for k in ("timer", "judge", *models)}
    final = {m: np.zeros(held.shape) for m in models}
    timers = np.array(timer_choices(tasks, steps))
    for f in families:
        out, rest = fam == f, fam != f
        choice["timer"][out] = timers[earliest_good(timers[:, rest], held[rest], tasks[rest])][out]
        choice["judge"][out] = first_pass(judge[out], tune(judge[rest], held[rest], tasks[rest]))
        for m in models:
            inner = np.zeros(held.shape)
            for g in families[families != f]:
                inner[fam == g] = done[m, tuple(sorted((f, g)))][g]
            final[m][out] = done[m, (f,)][f]
            choice[m][out] = first_pass(final[m][out], tune(inner[rest], held[rest], tasks[rest]))
    choice["run_to_the_end"] = np.full(len(dense), held.shape[1] - 1)
    choice["simulator_first_true"] = first_pass(now.astype(float), 0.5)
    choice["perfect_stop"] = first_pass(held.astype(float), 0.5)
    names = np.unique(tasks)
    per_task = {k: np.array([outcome(held, c)[tasks == t].mean() for t in names]) for k, c in choice.items()}
    rng, group = np.random.default_rng(0), np.array([FAMILY[t] for t in names])
    by_task = rng.integers(len(names), size=(5000, len(names)))
    by_family = [np.concatenate([np.flatnonzero(group == f) for f in rng.choice(families, len(families))]) for _ in range(5000)]
    report = {}
    for k, c in choice.items():
        gains = {}
        for base in ("timer", "judge", "after_hold"):
            d = per_task[k] - per_task[base]
            gains[f"gain_over_{base}"] = dict(
                mean=float(d.mean()), by_task=np.quantile(d[by_task].mean(1), [.025, .975]).tolist(),
                by_family=np.quantile([d[i].mean() for i in by_family], [.025, .975]).tolist())
        report[k] = dict(success=float(per_task[k].mean()), mean_step=float(steps[c].mean()), **gains,
                         success_by_task=dict(zip(names.tolist(), per_task[k].round(3).tolist())),
                         step_by_task={str(t): float(steps[c[tasks == t]].mean()) for t in names})
        if k in final or k == "judge":
            report[k]["ranks_held_above"] = ranking(final.get(k, judge), held)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True, help="One folder for each labels file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if len(args.labels) != len(args.scores):
        parser.error("Give one scores folder for each labels file")
    data = [r for l, s in zip(args.labels, args.scores) for r in load(l, s)]
    summary = evaluate(data, args.jobs)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    for method, r in summary.items():
        g = r["gain_over_timer"]
        print(f"{method:21s} success {r['success']:.3f}  step {r['mean_step']:4.0f}  over timer {g['mean']:+.3f} "
              f"by task [{g['by_task'][0]:+.3f}, {g['by_task'][1]:+.3f}] by family [{g['by_family'][0]:+.3f}, "
              f"{g['by_family'][1]:+.3f}]  {r.get('ranks_held_above', '')}")
