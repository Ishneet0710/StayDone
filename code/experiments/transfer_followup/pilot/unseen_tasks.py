"""Stop on tasks the model has never seen. Leaves out one LIBERO-Goal task at a time.

Every model, threshold and timer is fitted on the other tasks only. A rule stops at the first check whose score passes
its threshold, or at the last check. Success means the goal still holds after the 100-step hold.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

EVALUATED = "libero_goal"


def load(labels, scores):
    rows = []
    for name, r in sorted(json.loads(labels.read_text()).items()):
        with np.load(scores / f"{name}.npz", allow_pickle=False) as data:
            records = json.loads(str(data["records"]))
            if [x["step"] for x in records] != r["steps"]:
                raise ValueError(f"Stops differ for {name}")
            rows.append(dict(name=name, task=r["task"], steps=np.array(r["steps"]), now=np.array(r["now"]),
                             held=np.array(r["held"]), judge=np.array([x["baseline"] for x in records]),
                             x=normalize(data["features"].astype(np.float64))))
    return rows


def fit(rows, target):
    x, y = np.concatenate([r["x"] for r in rows]), np.concatenate([r[target] for r in rows])
    # Each rollout counts once, so tasks with 13 checks do not outweigh tasks with three.
    weight = np.concatenate([np.full(len(r["x"]), 1 / len(r["x"])) for r in rows])
    return LogisticRegression(C=10, max_iter=1000).fit(x, y, sample_weight=weight * len(y) / weight.sum())


def first_pass(score, threshold):
    ok = score >= threshold
    return np.where(ok.any(1), ok.argmax(1), score.shape[1] - 1)


def outcome(held, choice):
    return held[np.arange(len(held)), choice]


def task_mean(success, tasks):
    return np.mean([success[tasks == t].mean() for t in np.unique(tasks)])


def best_threshold(score, held, tasks):
    grid = np.unique(np.quantile(score, np.linspace(0, 1, 101)))
    value = [task_mean(outcome(held, first_pass(score, g)), tasks) for g in grid]
    return grid[int(np.flatnonzero(np.isclose(value, max(value)))[-1])]  # The most cautious of equal thresholds.


def evaluate(rows):
    dense = [r for r in rows if r["task"].startswith(EVALUATED)]
    tasks = np.array([r["task"] for r in dense])
    held, now = np.stack([r["held"] for r in dense]), np.stack([r["now"] for r in dense])
    judge, steps = np.stack([r["judge"] for r in dense]), dense[0]["steps"]
    names = np.unique(tasks)
    choice = {k: np.zeros(len(dense), int) for k in ("timer", "judge", "current_state", "after_hold")}
    for task in names:
        out, rest = tasks == task, tasks != task
        choice["timer"][out] = np.mean([held[tasks == t].mean(0) for t in names if t != task], 0).argmax()
        choice["judge"][out] = first_pass(judge[out], best_threshold(judge[rest], held[rest], tasks[rest]))
        for key, target in (("current_state", "now"), ("after_hold", "held")):
            # Scores for choosing the threshold come from models that skipped the scored task as well.
            inner = np.zeros(held.shape)
            for other in names[names != task]:
                model = fit([r for r in rows if r["task"] not in (task, other)], target)
                for i in np.flatnonzero(tasks == other):
                    inner[i] = model.predict_proba(dense[i]["x"])[:, 1]
            model = fit([r for r in rows if r["task"] != task], target)
            score = np.stack([model.predict_proba(dense[i]["x"])[:, 1] for i in np.flatnonzero(out)])
            choice[key][out] = first_pass(score, best_threshold(inner[rest], held[rest], tasks[rest]))
    choice["run_to_the_end"] = np.full(len(dense), held.shape[1] - 1)
    choice["simulator_first_true"] = first_pass(now.astype(float), 0.5)
    choice["perfect_stop"] = first_pass(held.astype(float), 0.5)
    result = {k: outcome(held, c) for k, c in choice.items()}
    rng, report = np.random.default_rng(0), {}
    draws = rng.integers(len(names), size=(5000, len(names)))
    per_task = {k: np.array([v[tasks == t].mean() for t in names]) for k, v in result.items()}
    for k in choice:
        gain = {}
        for base in ("timer", "judge"):
            diff = per_task[k] - per_task[base]
            gain[f"gain_over_{base}"] = [float(diff.mean()), *np.quantile(diff[draws].mean(1), [.025, .975]).tolist()]
        report[k] = dict(success=float(result[k].mean()), mean_step=float(steps[choice[k]].mean()), **gain,
                         by_task=dict(zip(names.tolist(), per_task[k].round(3).tolist())),
                         step_by_task={str(t): float(steps[choice[k][tasks == t]].mean()) for t in names})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = evaluate(load(args.labels, args.scores))
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    for method, r in summary.items():
        low, high = r["gain_over_timer"][1:]
        print(f"{method:22s} success {r['success']:.3f}  step {r['mean_step']:5.0f}  "
              f"over timer {r['gain_over_timer'][0]:+.3f} [{low:+.3f}, {high:+.3f}]")
