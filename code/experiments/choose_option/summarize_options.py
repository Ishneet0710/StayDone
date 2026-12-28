"""Is there anything for a learned chooser to gain? Reads collect_options.py output. Needs no GPU.

Rules are compared on the same saved states. "each state" picks the best option from half of the repeats and scores it on
the other half, so luck cannot count as skill. It is a cautious estimate. "each state, lucky" picks and scores on the same
repeats and is too high. The truth lies between them.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

OPTIONS = ("continue", "stop", "back_up", "home")


def load(root):
    rows, trunks = [], []
    for path in sorted(root.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
        trunks.append(dict(task=meta["task"], success=meta["trunk_success"]))
        steps = sorted({r["step"] for r in meta["results"]})
        for s in steps:
            outcome = {o: [r["success"] for r in meta["results"] if r["step"] == s and r["option"] == o] for o in OPTIONS}
            rows.append(dict(task=meta["task"], seed=meta["seed"], when=round(s / meta["limit"], 1), outcome=outcome))
    return rows, trunks


def table(rows, repeats):
    """States x options x repeats. The stop option has no randomness, so its one result is repeated."""
    return np.array([[(r["outcome"][o] * repeats)[:repeats] for o in OPTIONS] for r in rows], float)


def grouped_rule(x, key):
    """The best option for each group, chosen without the scored state's own results."""
    mean, out = x.mean(2), np.zeros(len(x))
    for i in range(len(x)):
        rest = np.array([k == key[i] and j != i for j, k in enumerate(key)])
        pool = mean[rest] if rest.any() else np.delete(mean, i, 0)
        out[i] = mean[i, pool.mean(0).argmax()]
    return out


def summarize(rows, seed=0):
    repeats = max(len(r["outcome"]["continue"]) for r in rows)
    x, tasks = table(rows, repeats), np.array([r["task"] for r in rows])
    halves = [(list(a), [i for i in range(repeats) if i not in a]) for a in combinations(range(repeats), repeats // 2)]
    picked = []
    for a, b in halves:
        score = x[:, :, a].mean(2)
        best = score == score.max(1, keepdims=True)  # Ties share the credit.
        picked.append((x[:, :, b].mean(2) * best).sum(1) / best.sum(1))
    rules = {f"always {o}": x[:, i].mean(1) for i, o in enumerate(OPTIONS)}
    rules["best for the time"] = grouped_rule(x, [r["when"] for r in rows])
    rules["best for the task"] = grouped_rule(x, list(tasks))
    rules["best for task and time"] = grouped_rule(x, [(r["task"], r["when"]) for r in rows])
    rules["each state"] = np.mean(picked, 0)
    rules["each state, lucky"] = x.mean(2).max(1)
    names, rng = np.unique(tasks), np.random.default_rng(seed)
    draws = [np.concatenate([np.flatnonzero(tasks == t) for t in rng.choice(names, len(names))]) for _ in range(2000)]
    fixed = max((k for k in rules if k.startswith(("always", "best"))), key=lambda k: rules[k].mean())
    report = {}
    for k, v in rules.items():
        d = v - rules["always continue"]
        e = v - rules[fixed]
        report[k] = dict(success=float(v.mean()), over_continue=[float(d.mean()), *np.quantile([d[i].mean() for i in draws], [.025, .975])],
                         over_best_rule=[float(e.mean()), *np.quantile([e[i].mean() for i in draws], [.025, .975])])
    mean = x.mean(2)
    return dict(states=len(rows), tasks=len(names), best_rule=fixed, rules=report, share_of_states=dict(
        nothing_works=float((mean.max(1) == 0).mean()), everything_but_stop_always_works=float((mean[:, [0, 2, 3]].min(1) == 1).mean()),
        continue_never_works_but_another_does=float(((mean[:, 0] == 0) & (mean.max(1) > 0)).mean())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows, trunks = [], []
    for root in args.input:
        a, b = load(root)
        rows, trunks = rows + a, trunks + b
    report = dict(rollouts=len(trunks), policy_alone=float(np.mean([t["success"] for t in trunks])), all=summarize(rows))
    for when in sorted({r["when"] for r in rows}):
        report[f"at {when} of the limit"] = summarize([r for r in rows if r["when"] == when])
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("rollouts", report["rollouts"], "policy alone %.3f" % report["policy_alone"])
    for name, r in report.items():
        if isinstance(r, dict):
            print(f"\n{name}: {r['states']} states, {r['tasks']} tasks, best fixed rule: {r['best_rule']}", r["share_of_states"])
            for k, v in r["rules"].items():
                print("  %-24s %.3f  over continue %+.3f [%+.3f, %+.3f]  over best rule %+.3f [%+.3f, %+.3f]" % (
                    k, v["success"], *v["over_continue"], *v["over_best_rule"]))
