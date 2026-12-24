"""Leave a whole LIBERO task out. Compare two fixed stops, not a closed-loop rollout."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import normalize

from paired_stops import STOPS


def load(paired, scores):
    labels = json.loads((paired / "labels.json").read_text())
    files = {p.stem: p for p in scores.glob("*.npz")}
    if not labels or set(files) != set(labels):
        raise ValueError("Expected exactly one feature file per prepared reset")
    rows, features = [], []
    for reset, pairs in sorted(labels.items()):
        with np.load(files[reset], allow_pickle=False) as cache:
            records = json.loads(str(cache["records"]))
            x = cache["features"]
        if (len(pairs) != 2 or len(records) != 2 or x.ndim != 2 or x.shape[0] != 2
                or not x.shape[1] or not np.isfinite(x).all()):
            raise ValueError(f"Invalid feature cache for {reset}")
        for i, (pair, record) in enumerate(zip(pairs, records)):
            if (record["split"] != "train" or pair["clip_id"] != record["clip_id"]
                    or record["step"] != pair["step"] or pair["step"] != STOPS[i]
                    or pair["later_step"] != STOPS[i + 1]
                    or not 0 <= record["baseline"] <= 1
                    or any(type(pair[k]) is not bool for k in ("current", "stop", "defer"))):
                raise ValueError(f"Clip or outcome mismatch for {reset}")
            rows.append(dict(pair, reset=reset, task=reset.rsplit("_", 1)[0],
                             baseline=record["baseline"]))
            features.append(x[i])
    return rows, normalize(np.asarray(features, dtype=np.float64))


def probabilities(train_x, y, test_x, classes):
    """Some source folds have no examples of one or more paired outcomes."""
    p = np.zeros((len(test_x), classes))
    if np.unique(y).size == 1:
        p[:, y[0]] = 1
    else:
        model = LogisticRegression(C=10, max_iter=500).fit(train_x, y)
        p[:, model.classes_] = model.predict_proba(test_x)
    return p


def decisions(rows, x):
    tasks = np.array([r["task"] for r in rows])
    if np.unique(tasks).size < 2:
        raise ValueError("Need at least two independent tasks")
    y = np.array([[r["current"], r["stop"], r["defer"]] for r in rows], dtype=int)
    result = [None] * len(rows)
    for task in np.unique(tasks):
        train = tasks != task
        indices = np.flatnonzero(~train)
        a, b = x[train], x[indices]
        current, stop, defer = y[train].T
        now = probabilities(a, current, b, 2)[:, 1]
        hold = probabilities(a, stop, b, 2)[:, 1]
        later = probabilities(a, defer, b, 2)[:, 1]
        joint = probabilities(a, 2 * stop + defer, b, 4)
        gain = Ridge(alpha=0.1).fit(a, stop - defer).predict(b)
        for j, idx in enumerate(indices):
            # A true decision ends now. The joint classes are 00, 01, 10 and 11.
            choice = dict(early=True, late=False, robometer=rows[idx]["baseline"] >= .5,
                          current=now[j] >= .5, hold=hold[j] >= .5,
                          separate=hold[j] >= .5 and hold[j] >= later[j],
                          direct=gain[j] >= 0,
                          paired=joint[j, 2:].sum() >= .5 and joint[j, 2] >= joint[j, 1])
            result[idx] = dict(rows[idx], early={k: bool(v) for k, v in choice.items()},
                               probabilities_00_01_10_11=joint[j].tolist())
    return result


def summarize(rows):
    """Match each rule's early fraction within each task and time by random choice."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["step"]].append(row)
    report = {}
    for method in rows[0]["early"]:
        wins = harms = steps = hits = 0
        expected = 0.0
        for group in groups.values():
            rate = sum(r["early"][method] for r in group) / len(group)
            for r in group:
                early = r["early"][method]
                steps += r["step"] if early else r["later_step"]
                hits += r["stop"] if early else r["defer"]
                wins += early and r["stop"] and not r["defer"]
                harms += early and r["defer"] and not r["stop"]
                expected += rate * r["stop"] + (1 - rate) * r["defer"]
        report[method] = dict(successes=hits, pairs=len(rows), mean_step=steps / len(rows),
                              rescues_vs_late=wins, harms_vs_late=harms,
                              expected_random_successes=expected)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictions = decisions(*load(args.paired, args.scores))
    report = {str(t): summarize([p for p in predictions if p["step"] == t])
              for t in STOPS[:-1]}
    with args.output.open("x") as out:
        json.dump(dict(by_decision_step=report, predictions=predictions), out, indent=2)
    print(json.dumps(report, indent=2))
