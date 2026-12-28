"""Leave each RoboEval task out in turn and compare stopping rules on it. Needs no GPU.

Development use: success is read at the stop. The final test replays each stop and holds still for 100 steps.
Every rule is tuned on the other tasks with one rule: the earliest setting within half a point of the best. A rule that
never fires stops at the limit. A run that the simulator ended before its stop counts as a failure.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

SLACK = 0.005
GROUP = {"pick_single_book_from_table": "books", "stack_single_book_shelf": "books"}  # Same scene, so left out together.
VIEWS = {"robometer": ("robometer",), "look": ("look",), "motion": ("motion",), "robometer+motion": ("robometer", "motion"),
         "look+motion": ("look", "motion"), "all": ("robometer", "look", "motion")}


def motion(actions, steps, limit):
    """What the policy is doing, from its own commands: size of recent moves, gripper commands and their last change."""
    a = np.asarray(actions, np.float32)
    grip, arm = a[:, -2:], a[:, :-2]
    move = np.linalg.norm(np.diff(arm, axis=0, prepend=arm[:1]), axis=1)
    out = []
    for s in steps:
        last = slice(max(0, s - 10), s), slice(max(0, s - 30), s)
        changed = np.flatnonzero(np.any(np.abs(np.diff(grip[:s], axis=0)) > 0.5, axis=1))
        out.append([np.log(move[last[0]].mean() + 1e-4), np.log(move[last[1]].mean() + 1e-4), np.log(move[:s].max() + 1e-4),
                    *grip[last[0]].mean(0), *grip[:s].mean(0), len(changed), (s - changed[-1] if len(changed) else s) / limit])
    return np.array(out, np.float32)


def load(inputs, traces, views):
    runs = []
    for name, r in sorted(json.loads((inputs / "labels.json").read_text()).items()):
        steps, x = np.array(r["steps"]), {}
        if "robometer" in views or "judge" in views:
            with np.load(inputs / "robometer" / f"{name}.npz") as z:
                if z["steps"].tolist() != r["steps"]:
                    raise ValueError(f"Checks differ for {name}")
                f = z["features"].astype(np.float32)
                x["robometer"], x["judge"] = f / np.linalg.norm(f, axis=1, keepdims=True), z["judge"].astype(float)
        if "look" in views:
            with np.load(inputs / "look" / f"{name}.npz") as z:
                x["look"] = z["x"].astype(np.float32).reshape(len(steps), -1)
        if "motion" in views:
            with np.load(traces / f"{name}.npz") as z:
                x["motion"] = motion(z["actions"], steps, r["limit"])
        runs.append(dict(r, name=name, group=GROUP.get(r["task"], r["task"]), steps=steps, now=np.array(r["now"]), x=x))
    return runs


def outcome(runs, stops):
    """stops: the check chosen for each run, or None for the limit."""
    out = []
    for r, c in zip(runs, stops):
        at = np.flatnonzero(r["steps"] == r["limit"]) if c is None else [c]
        out.append(bool(len(at)) and bool(r["now"][at[0]]))
    return np.array(out)


def stop_steps(runs, stops):
    return np.array([min(r["limit"], r["length"]) if c is None else r["steps"][c] for r, c in zip(runs, stops)], float)


def first_pass(runs, scores, threshold):
    out = []
    for r, s in zip(runs, scores):
        ok = np.flatnonzero((s >= threshold) & (r["steps"] < r["limit"]))
        out.append(int(ok[0]) if len(ok) else None)
    return out


def timer(runs, fraction):
    out = []
    for r in runs:
        c = int(np.abs(r["steps"] - fraction * r["limit"]).argmin())
        gone = r["length"] < fraction * r["limit"] - 0.5 * r["steps"][0]  # The run ended before the timer.
        out.append(None if gone or r["steps"][c] == r["limit"] else c)
    return out


def task_mean(value, runs):
    task = np.array([r["task"] for r in runs])
    return float(np.mean([value[task == t].mean() for t in np.unique(task)]))


def earliest_good(runs, settings):
    """settings: list of stop lists. Returns the index of the earliest one within SLACK of the best."""
    value = np.array([task_mean(outcome(runs, s), runs) for s in settings])
    good = np.flatnonzero(value >= value.max() - SLACK)
    return int(good[np.argmin([task_mean(stop_steps(runs, settings[i]), runs) for i in good])])


def tune(runs, scores):
    grid = np.append(np.unique(np.quantile(np.concatenate(scores), np.linspace(0, 1, 101))), np.inf)
    return grid[earliest_good(runs, [first_pass(runs, scores, g) for g in grid])]


def fit(train, view, dims=200, seed=0):
    """Logistic model on the joined views. Wide views are first cut to their main directions in the training runs."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression

    y = np.concatenate([r["now"] for r in train])
    weight = np.concatenate([np.full(len(r["now"]), 1 / len(r["now"])) for r in train])
    parts, blocks = [], []
    for name in VIEWS[view]:
        x = np.concatenate([r["x"][name] for r in train])
        if x.shape[1] > 1000:
            pick = np.random.default_rng(seed).permutation(len(x))[:4000]
            p = PCA(min(dims, len(pick) - 1), svd_solver="randomized", random_state=seed).fit(x[pick])
            z = p.transform(x)
            scale = z.std() + 1e-8
            parts.append(lambda v, p=p, s=scale: p.transform(v) / s)
        else:
            m, scale = x.mean(0), x.std(0) + 1e-6
            parts.append(lambda v, m=m, s=scale: (v - m) / s)
        blocks.append(parts[-1](x))
    model = LogisticRegression(C=0.1, max_iter=2000).fit(np.hstack(blocks), y, sample_weight=weight * len(y) / weight.sum())
    return lambda r: model.decision_function(np.hstack([f(r["x"][n]) for f, n in zip(parts, VIEWS[view])]))


def evaluate(runs, views, jobs=1):
    from joblib import Parallel, delayed

    group = np.array([r["group"] for r in runs])
    groups = np.unique(group)
    pick = lambda m: [r for r, k in zip(runs, m) if k]

    def predict(view, out):
        model = fit(pick(~np.isin(group, out)), view)
        return {g: [model(r) for r in pick(group == g)] for g in out}

    # A model that skipped groups a and b serves twice: to tune for a with scores on b, and the other way round.
    todo = [(v, out) for v in views for out in [(g,) for g in groups] + list(combinations(groups, 2))]
    done = dict(zip(todo, Parallel(n_jobs=jobs, prefer="threads")(delayed(predict)(*t) for t in todo)))
    fractions = np.arange(0.1, 1.001, 0.05)
    stops = {k: [None] * len(runs) for k in ("run_to_limit", "borrowed_timer", "judge", *views, "own_timer", "perfect_stop")}
    scores = {v: [None] * len(runs) for v in ("judge", *views)}

    def put(name, where, values):
        for i, v in zip(np.flatnonzero(where), values):
            name[i] = v

    for g in groups:
        out, rest = group == g, group != g
        k = earliest_good(pick(rest), [timer(pick(rest), f) for f in fractions])
        put(stops["borrowed_timer"], out, timer(pick(out), fractions[k]))
        judge = [r["x"]["judge"] for r in runs]
        put(scores["judge"], out, [r["x"]["judge"] for r in pick(out)])
        put(stops["judge"], out, first_pass(pick(out), scores_of(judge, out), tune(pick(rest), scores_of(judge, rest))))
        for v in views:
            inner = [None] * len(runs)
            for h in groups[groups != g]:
                put(inner, group == h, done[v, tuple(sorted((g, h)))][h])
            put(scores[v], out, done[v, (g,)][g])
            put(stops[v], out, first_pass(pick(out), scores_of(scores[v], out), tune(pick(rest), scores_of(inner, rest))))
    task = np.array([r["task"] for r in runs])
    for t in np.unique(task):
        m = task == t
        k = earliest_good(pick(m), [timer(pick(m), f) for f in fractions])
        put(stops["own_timer"], m, timer(pick(m), fractions[k]))
    put(stops["perfect_stop"], np.ones(len(runs), bool), first_pass(runs, [r["now"].astype(float) for r in runs], 0.5))
    return stops, scores


def scores_of(values, where):
    return [values[i] for i in np.flatnonzero(where)]


def report(runs, stops, scores, seed=0):
    from sklearn.metrics import roc_auc_score

    task = np.array([r["task"] for r in runs])
    names = np.unique(task)
    by = {k: np.array([outcome(runs, s)[task == t].mean() for t in names]) for k, s in stops.items()}
    draw = np.random.default_rng(seed).integers(len(names), size=(5000, len(names)))
    out = {}
    for k, s in stops.items():
        out[k] = dict(success=float(by[k].mean()), mean_step=task_mean(stop_steps(runs, s), runs), by_task=dict(zip(names, by[k].round(3).tolist())))
        for base in ("run_to_limit", "borrowed_timer", "judge"):
            d = by[k] - by[base]
            out[k][f"over_{base}"] = [float(d.mean()), *np.quantile(d[draw].mean(1), [.025, .975]).tolist()]
        if k in scores:
            y = np.concatenate([r["now"] for r in runs])
            undone = np.concatenate([~r["now"] & (np.cumsum(r["now"]) > 0) for r in runs])
            v, t = np.concatenate(scores[k]), np.repeat(task, [len(r["now"]) for r in runs])
            auc = lambda bad: [roc_auc_score(y[m], v[m]) for n in names for m in [(t == n) & (y | bad)] if y[m].any() and (~y[m]).any()]
            out[k]["ranks_done_above"] = dict(not_yet=float(np.mean(auc(~y & ~undone))), undone=float(np.mean(auc(undone))))
    return out


def show(result):
    for k, r in result.items():
        rank = r.get("ranks_done_above")
        print("%-18s %.3f @%3.0f  over limit %+.3f [%+.3f, %+.3f]  timer %+.3f [%+.3f, %+.3f]  judge %+.3f [%+.3f, %+.3f]" % (
            k, r["success"], r["mean_step"], *r["over_run_to_limit"], *r["over_borrowed_timer"], *r["over_judge"]),
            "" if rank is None else " ranks done above not-yet %.2f undone %.2f" % (rank["not_yet"], rank["undone"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Folder with labels.json, robometer/ and look/")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--views", nargs="+", default=list(VIEWS), choices=list(VIEWS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    rows = load(args.inputs, args.traces, {"judge", *(n for v in args.views for n in VIEWS[v])})
    chosen, scored = evaluate(rows, args.views, args.jobs)
    result = report(rows, chosen, scored)
    show(result)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
