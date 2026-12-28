"""Does a success detector change its answer when only the arm has moved? Reads scored export_views.py clips. No GPU.

Detectors: the frozen Robometer judge, and heads trained on its features from ordinary rollouts (unseen_families.py),
always without the family of the task being tested. Each threshold is the one that best separates done_away from
undone_away, the two cases that ordinary rollouts contain. It is then applied to the arm-home views, where the right
answers are 1 for done_home and 0 for undone_home. Tasks count equally, and intervals resample tasks.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_followup" / "pilot"))
from unseen_families import FAMILY, MODELS, fit, load, training_rows  # noqa: E402


def threshold(done, undone):
    cuts = np.unique(np.r_[done, undone])
    return cuts[np.argmax([(done >= c).mean() + (undone < c).mean() for c in cuts])]


def higher(a, b):
    """Chance that a paired score in a is above the one in b; ties count half."""
    return (a > b) + 0.5 * (a == b)


def report(score, tasks, kind, rng):
    """score maps a view to one value per run."""
    s = {v: score[f"{kind}/{v}"] for v in ("undone_away", "done_away", "done_home")}
    cut = threshold(s["done_away"], s["undone_away"])
    values = {f"called_done/{v}": x >= cut for v, x in s.items()}
    values["done_away_above_done_home"] = higher(s["done_away"], s["done_home"])
    values["done_home_above_undone_away"] = higher(s["done_home"], s["undone_away"])
    if kind == "still":
        start = score["still/undone_home"]
        values["called_done/undone_home"] = start >= cut
        values["done_home_above_undone_home"] = higher(s["done_home"], start)
    names = np.unique(tasks)
    draws = rng.integers(len(names), size=(5000, len(names)))
    out = {}
    for k, v in values.items():
        t = np.array([np.mean(v[tasks == n]) for n in names])
        out[k] = [float(t.mean()), *np.quantile(t[draws].mean(1), [.025, .975]).tolist()]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views", type=Path, required=True, help="Folder with the scored views")
    p.add_argument("--labels", type=Path, nargs="+", help="Ordinary rollouts, as for unseen_families.py")
    p.add_argument("--scores", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    tasks, judge, x = [], [], []
    for path in sorted(args.views.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            records = json.loads(str(d["records"]))
            f = d["features"].astype(np.float32)
        views = [r["view"] for r in records]
        tasks.append(records[0]["task"])
        judge.append([r["baseline"] for r in records])
        x.append(f / np.linalg.norm(f, axis=1, keepdims=True))
    tasks, x, scores = np.array(tasks), np.stack(x), {"judge": np.array(judge)}
    if args.labels:
        rows = [r for a, b in zip(args.labels, args.scores, strict=True) for r in load(a, b)]
        family = np.array([FAMILY[t] for t in tasks])
        for model in ("current_state", "after_hold"):
            target, switched = MODELS[model]
            scores[model] = np.zeros(x.shape[:2])
            for f in np.unique(family):
                head, out = fit(training_rows(rows, (f,), switched), target), family == f
                scores[model][out] = head.predict_proba(x[out].reshape(-1, x.shape[-1]))[:, 1].reshape(-1, x.shape[1])
    summary = dict(runs=len(tasks), tasks=len(np.unique(tasks)), detectors={})
    print(summary["runs"], "runs", summary["tasks"], "tasks")
    for name, s in scores.items():
        by_view = {v: s[:, k] for k, v in enumerate(views)}
        summary["detectors"][name] = {k: report(by_view, tasks, k, np.random.default_rng(0)) for k in ("still", "film")}
        for kind, r in summary["detectors"][name].items():
            print(name, kind)
            for k, v in r.items():
                print(f"  {k:30s} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
