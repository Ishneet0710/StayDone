"""Freeze four matched source heads, then evaluate on labeled ManiSkill clips."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from analyze_multisource import libero_training_pairs, probe_pairs, remove_pairs, sample_balanced
from analyze_roboeval import load_target
from analyze_transfer import ROOT, episode_arrays, original, paired_interval


NAMES = ("libero_continued", "libero_cut", "mixed_continued", "mixed_cut")
BUDGET = 96
ROBOEVAL_FRACTION = 0.25
TRAINING_SEEDS = tuple(range(1470, 1500))


def make_sources():
    libero, lx = original.load_features(ROOT / "features")
    (normal, nx), (probe, px), (early, ex) = load_target(ROOT / "roboeval-completed" / "features")
    rows = early + normal
    features = np.vstack((lx, ex, nx, px))
    labels = np.array([row["y"] for row in libero] + [int(r["goal_holds"]) for r in rows + probe])
    continued = libero_training_pairs(libero)
    cut_indices = {(r["suite"], r["task_id"], r["attempt"], r["y"]): i for i, r in enumerate(libero)
                   if r["split"] == "train" and r["variant"] == "cut"}
    libero_cut = {}
    for pairs in continued.values():
        for i in np.asarray(pairs).ravel():
            r = libero[i]
            libero_cut[i] = cut_indices[r["suite"], r["task_id"], r["attempt"], r["y"]]

    by_episode = defaultdict(list)
    for i, row in enumerate(rows):
        by_episode[row["task"], row["seed"]].append(i)
    validated = {(probe[a]["task"], probe[a]["seed"]): (b, a) for a, b in probe_pairs(probe)}
    robo, robo_cut = defaultdict(list), {}
    robo_pairs_with_undo = 0
    for key, indices in sorted(by_episode.items()):
        trace = sorted(indices, key=lambda i: rows[i]["step"])
        pos = [i for i in trace if rows[i]["goal_holds"]]
        cut_neg = [i for i in trace if rows[i]["step"] < rows[pos[0]]["step"] and not rows[i]["goal_holds"]]
        cut_pair = len(lx) + cut_neg[-1], len(lx) + pos[0]
        if key in validated:
            cont_pair = tuple(len(lx) + len(rows) + i for i in validated[key])
            robo_pairs_with_undo += 1
        else:
            neg = [i for i in trace if not rows[i]["goal_holds"]][-1]
            cont_pair = len(lx) + neg, len(lx) + pos[-1]
            robo_pairs_with_undo += bool(rows[neg]["previously_reached"])
        robo[key[0]].append(cont_pair)
        robo_cut.update(zip(cont_pair, cut_pair))
    return libero, features, labels, continued, robo, libero_cut | robo_cut, robo_pairs_with_undo


def lock_heads(path):
    if path.exists():
        raise FileExistsError(f"Locked model already exists at {path}")
    libero, x, y, data_l, data_r, cut, undo = make_sources()
    n_r = int(BUDGET * ROBOEVAL_FRACTION)
    cal = episode_arrays(libero, "calibration")[0].ravel()
    params = defaultdict(list)
    for seed in TRAINING_SEEDS:
        rng = np.random.default_rng(seed)
        core = sample_balanced(data_l, BUDGET - n_r, rng)
        tail = sample_balanced(remove_pairs(data_l, core), n_r, rng)
        other = sample_balanced(data_r, n_r, rng)
        common = np.vstack(list(core.values()))
        for name, extra in (("libero", tail), ("mixed", other)):
            indices = np.vstack((common, *extra.values())).ravel()
            for variant, ix in (("continued", indices), ("cut", np.array([cut[i] for i in indices]))):
                np.testing.assert_equal(y[ix], np.tile([0, 1], BUDGET))
                assert len(np.unique(ix)) == 2 * BUDGET and not np.intersect1d(ix, cal).size
                head = LogisticRegression(C=10, max_iter=200).fit(x[ix], y[ix])
                params[name + "_" + variant].append(np.r_[head.intercept_, head.coef_.ravel()])
    # Averaging linear logits yields a single fixed head per condition.
    coefs = np.stack([np.mean(params[name], axis=0) for name in NAMES])
    scores = expit(x[cal] @ coefs[:, 1:].T + coefs[:, 0])
    thresholds = [original.fit_threshold(score, y[cal]) for score in scores.T]
    frozen_threshold = original.fit_threshold(np.array([libero[i]["baseline"] for i in cal]), y[cal])
    meta = {
        "training": "96 labeled source rollouts per draw, one positive and one negative clip per rollout. Mixed training replaces 24 LIBERO episodes with RoboEval episodes. Cut and continued use identical source episodes and label counts. Same frozen Robometer-4B encoder. The 30 heads per condition are averaged in logit space. Thresholds are calibrated on held-out LIBERO Goal.",
        "roboeval_available_pairs": sum(map(len, data_r.values())),
        "roboeval_continued_undo_pairs_available": undo,
        "training_seeds": list(TRAINING_SEEDS),
        "source_pairs_per_class": BUDGET,
        "mixed_roboeval_pairs_per_class": n_r,
    }
    np.savez_compressed(path, weights=coefs, thresholds=thresholds,
                        frozen_threshold=frozen_threshold, meta=json.dumps(meta))


def read_clips(path):
    records, arrays = [], []
    for item in sorted(path.glob("*.npz")):
        with np.load(item, allow_pickle=False) as data:
            batch = json.loads(str(data["records"]))
            features = data["features"]
            assert len(batch) == len(features)
            records.extend(batch)
            arrays.append(features)
    if not arrays:
        raise ValueError("No ManiSkill score files available")
    x = np.vstack(arrays)
    assert np.isfinite(x).all()
    return records, x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def metrics(rows, names, thresholds, pairs=False):
    task = np.array([r["task"] for r in rows])
    y = np.array([r["success"] for r in rows], dtype=bool)
    if not len(rows):
        return None
    pred = {name: np.array([r["scores"][name] for r in rows]) for name in names}
    results, per_task, order_ok = {}, {}, {}
    if pairs:
        grouped = defaultdict(dict)
        for i, r in enumerate(rows):
            grouped[r["task"], r["seed"]][r["condition"]] = i
        pair_indices = np.array([(g["preserve"], g["displace"]) for g in grouped.values()
                                 if "preserve" in g and "displace" in g
                                 and y[g["preserve"]] and not y[g["displace"]]], dtype=int)
    for name, scores in pred.items():
        accept = scores >= thresholds[name]
        tasks = {t: float(roc_auc_score(y[task == t], scores[task == t])) for t in np.unique(task)
                 if np.unique(y[task == t]).size == 2}
        per_task[name] = tasks
        row = {
            "false_accepts": int((accept & ~y).sum()),
            "false_rejects": int((~accept & y).sum()),
            "balanced_accuracy": original.accuracy(accept, y) if np.unique(y).size == 2 else None,
            "task_macro_auroc": float(np.mean(list(tasks.values()))) if tasks else None,
            "per_task_auroc": tasks,
            "pooled_auroc": float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else None,
        }
        if pairs and len(pair_indices):
            a, b = pair_indices.T
            order_ok[name] = scores[a] > scores[b]
            row["verified_undo_pairs"] = len(a)
            row["correct_undo_order"] = int(order_ok[name].sum())
            row["false_accepts_on_verified_undos"] = int(accept[b].sum())
            row["false_rejects_on_paired_preserved_goals"] = int((~accept[a]).sum())
        results[name] = row
    deltas = {}
    mix = per_task["mixed_continued"]
    if len(mix) >= 2:
        tasks = np.array(sorted(mix))
        for name in names:
            if name != "mixed_continued":
                by_task = [mix[t] - per_task[name][t] for t in tasks]
                deltas[name] = paired_interval(np.array(by_task), tasks)
    report = {"n": len(rows), "positives": int(y.sum()), "models": results,
              "paired_task_auroc_delta_vs_reference": deltas}
    if order_ok:
        task_pairs = task[pair_indices[:, 0]]
        report["verified_undo_pairs_by_task"] = {
            t: int((task_pairs == t).sum()) for t in np.unique(task_pairs)
        }
        if np.unique(task_pairs).size >= 2:
            report["paired_task_undo_order_delta_vs_reference"] = {
                name: paired_interval(order_ok["mixed_continued"].astype(float) - ordered, task_pairs)
                for name, ordered in order_ok.items() if name != "mixed_continued"
            }
    return report


def evaluate(weights, files, output):
    with np.load(weights, allow_pickle=False) as data:
        coef = data["weights"]
        meta = json.loads(str(data["meta"]))
        thresholds = dict(zip(NAMES, data["thresholds"].tolist()))
        thresholds["robometer"] = float(data["frozen_threshold"])
    rows, x = read_clips(files)
    keys = {(r["task"], r["seed"], r["condition"]) for r in rows}
    assert len(keys) == len(rows)
    assert all(r["step"] == (60 if r["condition"] == "natural" else 160) for r in rows)
    assert all(r["success_before_intervention"] for r in rows if r["condition"] == "displace")
    scores = expit(x @ coef[:, 1:].T + coef[:, 0])
    names = (*NAMES, "robometer")
    predictions = [dict(r, scores=dict(zip(names, [*p.tolist(), r["baseline"]])))
                   for r, p in zip(rows, scores)]
    goal_pairs = [r for r in predictions if r["condition"] in ("preserve", "displace")]
    natural = [r for r in predictions if r["condition"] == "natural"]
    endpoints = {(r["task"], r["seed"]): r for r in goal_pairs if r["condition"] == "preserve"}
    errors = sum(endpoints[r["task"], r["seed"]]["success_before_intervention"] != r["success_before_intervention"]
                 for r in goal_pairs if r["condition"] == "displace")
    assert errors == 0
    report = {
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "training": meta,
        "thresholds": thresholds,
        "scope": "All evaluations use freshly rendered ManiSkill seeds and keep ManiSkill out of the linear-head training and threshold calibration. Robometer-4B backbone pretraining included ManiSkill scenes via FAILSafe as reported in the Robometer training data table. The controlled displacement probe changes a simulator object's pose after a verified goal. It measures recognition of constructed undo states.",
        "evaluated_tasks": sorted({r["task"] for r in predictions}),
        "natural_at_step_60": metrics(natural, names, thresholds),
        "paired_end_states_at_step_160": metrics(goal_pairs, names, thresholds, pairs=True),
        "after_100_control_steps": metrics([dict(r, success=r["after_hold"]) for r in goal_pairs],
                                          names, thresholds),
        "predictions": predictions,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.features:
        evaluate(args.weights, args.features, args.output)
    else:
        lock_heads(args.weights)


if __name__ == "__main__":
    main()
