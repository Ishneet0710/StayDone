"""Shared study IO, prefix-only features, and split checks."""
from pathlib import Path
import json
import numpy as np

from holds import HERE, SOURCES, TARGETS, grid, plan
from roboeval_timing import FORCED_TERMINATIONS


def motor(cmds, t, limit):
    """No task ID, image or action later than t. Commands are binary in RoboEval."""
    a = np.asarray(cmds[:t], dtype=np.float32)
    if len(a) != t or t > limit or not np.isin(a, (0, 1)).all():
        raise ValueError("Invalid prefix")
    changes = np.diff(a, axis=0)
    return np.concatenate(([t/limit, t/400], a[0], a[-1], a.mean(0), a[-10:].mean(0),
                           (changes < 0).sum(0), (changes > 0).sum(0),
                           (changes[-10:] < 0).sum(0), (changes[-10:] > 0).sum(0)))


def validate(row, tag, task, split, seed):
    _, limit, timer = SOURCES[task]
    cmds = row["commands"]
    rules = plan(cmds, limit, timer)
    timeline = grid(limit, rules["guarded"])
    if split == "fresh":
        rules["fixed"] = rules[TARGETS[task][2]]
    else:
        rules = {}
    if ((row["task"], row["limit"], row["seed"], row["split"], row["tag"]) !=
            (task, limit, seed, split, tag) or row["rules"] != rules or row["timeline"] != timeline
            or len(cmds) != len(row["predicates"]) or set(map(int, row["holds"])) != set(timeline) | set(rules.values())):
        raise ValueError(f"Metadata mismatch {tag}")
    for stop, b in row["holds"].items():
        t = int(stop)
        if (b["planned_stop"] != t or b["steps"] != min(len(cmds), t)
                or not b["prefix_exact"] or b["initial_fingerprint"] != row["initial"]
                or b["pred_at_stop"] != (row["predicates"][b["steps"]-1] == "1")):
            raise ValueError(f"Prefix mismatch {tag} {t}")
        if b["forced_failure"]:
            if b["end"] or row["termination"] not in FORCED_TERMINATIONS:
                raise ValueError(f"Bad forced failure {tag}")
        elif (t > len(cmds) or not b["checkpoint_fingerprint"] or len(b["hold"]) != 100
              or b["end"] != (b["hold"][-1] == "1") or b["all_hold"] != ("0" not in b["hold"])):
            raise ValueError(f"Hold mismatch {tag} {t}")


def load_rows(root=Path("runs"), folder=HERE):
    jobs = { (s, int(i)): job for s,i,job in
             (line.split() for line in (folder/"holds.tsv").read_text().splitlines()) }
    rows = []
    for task in SOURCES:
        seen = set()
        for split, first, n in [("train", 8000000, 16), ("calibration", 9000000, 6), ("fresh", 8500000, 16)]:
            if split == "fresh" and task not in TARGETS:
                continue
            for seed in range(first, first+n):
                job = jobs["fresh" if split == "fresh" else "source", seed % 2]
                tag = f"{task}_{seed}_r0"
                row = json.loads((root/("sd850-holds-"+job)/(tag+".json")).read_text())
                validate(row, tag, task, split, seed)
                # Other legacy reset hashes contain only the fixed initial robot pose.
                if task in {"CubeHandover", "StackTwoBlocks", "LiftPot", "PickSingleBookFromTable"} and row["initial"] in seen:
                    raise ValueError(f"Repeated reset {tag}")
                seen.add(row["initial"])
                rows.append(row)
    return rows


def points(rows):
    # Only the common grid can be used to learn or choose a stopping policy.
    # Off-grid fixed and timer points on fresh scenes are for acceptance only.
    for r in rows:
        times = set(r["timeline"])
        if r["split"] == "fresh":
            times.update(r["rules"][k] for k in ["timer", "fixed", "guarded"])
        for t in sorted(times):
            b = r["holds"][str(t)]
            if b["forced_failure"] or t < 10:
                continue
            yield dict(tag=r["tag"], task=r["task"], split=r["split"], t=t,
                       frame=t//10*10, now=int(b["pred_at_stop"]), held=int(b["end"]),
                       grid=t in r["timeline"], motor=motor(r["commands"], t, r["limit"]).tolist())


def split_masks(pts, exclude):
    train = np.array([p["task"] != exclude and p["split"] == "train" and p["grid"] for p in pts])
    cal = np.array([p["task"] != exclude and p["split"] == "calibration" and p["grid"] for p in pts])
    ev = np.array([p["split"] == "fresh" and (exclude is None or p["task"] == exclude) for p in pts])
    if not train.any() or not cal.any() or not ev.any() or np.any(train & (cal | ev)):
        raise ValueError("Empty or overlapping splits")
    return train, cal, ev


def standardize(x, train):
    mu, sd = x[train].mean(0), x[train].std(0)
    return (x-mu)/np.maximum(sd, 1.e-4), mu, sd
