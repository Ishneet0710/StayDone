"""Compare task-suite and benchmark mixtures at a matched label budget."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from analyze_roboeval import load_target
from analyze_transfer import ROOT, episode_arrays, original, paired_interval


BUDGETS = (48, 96)
SEEDS = range(1470, 1500)
SPATIAL = "libero_spatial"
OBJECT = "libero_object"


def libero_training_pairs(rows):
    cut = {(r["suite"], r["task_id"], r["attempt"], r["y"])
           for r in rows if r["split"] == "train" and r["variant"] == "cut"}
    episodes = defaultdict(dict)
    pairs = defaultdict(list)
    for i, r in enumerate(rows):
        key = r["suite"], r["task_id"], r["attempt"]
        if r["split"] == "train" and r["variant"] == "continued" and (*key, r["y"]) in cut:
            episodes[key][r["y"]] = i
    for (suite, task, _), episode in sorted(episodes.items()):
        if set(episode) == {0, 1}:
            pairs[suite, task].append((episode[0], episode[1]))
    return pairs


def roboeval_training_pairs(rows, offset):
    episodes = defaultdict(list)
    pairs = defaultdict(list)
    for i, r in enumerate(rows):
        episodes[r["task"], r["seed"]].append(i)
    for (task, _), ids in sorted(episodes.items()):
        positive = min((i for i in ids if rows[i]["goal_holds"]), key=lambda i: rows[i]["step"])
        negative = max((i for i in ids if not rows[i]["goal_holds"]), key=lambda i: rows[i]["step"])
        pairs[task].append((offset + negative, offset + positive))
    return pairs


def sample_balanced(pool, count, rng):
    keys = list(pool)
    extra = set(rng.permutation(len(keys))[:count % len(keys)])
    selected = {}
    for j, key in enumerate(keys):
        n = count // len(keys) + (j in extra)
        selected[key] = rng.permutation(np.asarray(pool[key]))[:n]
        assert len(selected[key]) == n
    return selected


def remove_pairs(pool, selected):
    return {key: sorted(set(pool[key]) - set(map(tuple, selected[key]))) for key in pool}


def metrics(scores, y, tasks, threshold):
    task_aurocs = {}
    for task in np.unique(tasks):
        sample = tasks == task
        if np.unique(y[sample]).size == 2:
            task_aurocs[str(task)] = float(roc_auc_score(y[sample], scores[sample]))
    return {
        "task_aurocs": task_aurocs,
        "pooled_auroc": float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else None,
        "balanced_accuracy": original.accuracy(scores >= threshold, y) if np.unique(y).size == 2 else None,
    }


def probe_pairs(rows):
    groups = defaultdict(dict)
    for i, row in enumerate(rows):
        groups[row["seed"]][row["intervention"]] = (i, row["goal_holds"])
    return [(stay[0], release[0]) for v in groups.values()
            if (stay := v.get("stay")) and (release := v.get("release")) and stay[1] and not release[1]]


def summarize(trials, paired_compare=None):
    result = {}
    average_tasks = {}
    for name, runs in trials.items():
        per_task = {task: float(np.mean([run["task_aurocs"][task] for run in runs]))
                    for task in runs[0]["task_aurocs"]}
        average_tasks[name] = per_task
        result[name] = {
            "task_macro_auroc": float(np.mean(list(per_task.values()))) if per_task else None,
            "mean_task_aurocs": per_task,
        }
        for key in ("pooled_auroc", "balanced_accuracy", "undo_pair_accuracy"):
            values = [r[key] for r in runs if r.get(key) is not None]
            if values:
                result[name][key] = float(np.mean(values))
    if paired_compare:
        challenger, reference = (average_tasks[name] for name in paired_compare)
        tasks = list(challenger)
        delta = np.array([challenger[t] - reference[t] for t in tasks])
        result["paired_task_auc_delta"] = dict(zip(tasks, delta.tolist()))
        if len(tasks) >= 4:
            result["task_bootstrap_95"] = paired_interval(delta, np.array(tasks))["interval_95"]
    return {"summary": result, "training_draws": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lr, lx = original.load_features(ROOT / "features")
    (normal, nx), (probe, px), (early, ex) = load_target(ROOT / "roboeval-completed" / "features")
    rx = np.vstack((ex, nx))
    rr = early + normal
    assert len(early) == 96 and len(normal) == 144
    features = np.vstack((lx, rx))
    labels = np.array([r["y"] for r in lr] + [int(r["goal_holds"]) for r in rr])
    source = libero_training_pairs(lr)
    per_suite = {suite: {key: pairs for key, pairs in source.items() if key[0] == suite}
                 for suite in (OBJECT, SPATIAL)}
    by_family = roboeval_training_pairs(rr, len(lx))
    assert len(source) == 20 and set(map(len, by_family.values())) == {12}
    cal = episode_arrays(lr, "calibration")[0].ravel()
    base = np.array([row["baseline"] for row in lr] + [row["baseline"] for row in rr])
    base_threshold = original.fit_threshold(base[cal], labels[cal])
    li, _, lt = episode_arrays(lr, "test")
    li = li[:, -1]
    ri = len(lx) + np.array([i for i, row in enumerate(early) if row["step"] == 80])
    rt = np.array([rr[i - len(lx)]["task"] for i in ri])
    assert len(li) == 200 and len(ri) == 48
    stay, release = np.transpose(probe_pairs(probe))
    assert len(stay) == 7
    probe_baseline = np.array([row["baseline"] for row in probe])
    output = {"libero_10": {}, "roboeval_held_benchmark": {}, "roboeval_held_family": {}}

    def fit(*selected):
        ids = np.vstack(selected)
        np.testing.assert_equal(labels[ids], np.tile([0, 1], (len(ids), 1)))
        assert len(ids) == budget and len(np.unique(ids)) == 2 * budget
        ids = ids.ravel()
        assert not np.intersect1d(ids, cal).size
        model = LogisticRegression(C=10, max_iter=200).fit(features[ids], labels[ids])
        threshold = original.fit_threshold(model.predict_proba(features[cal])[:, 1], labels[cal])
        return model, threshold

    def check(model_and_threshold, indices, tasks, use_probe=False):
        model, threshold = model_and_threshold
        result = metrics(model.predict_proba(features[indices])[:, 1], labels[indices], tasks, threshold)
        if use_probe:
            scores = model.predict_proba(px)[:, 1]
            result["undo_pair_accuracy"] = float((scores[stay] > scores[release]).mean())
        return result

    for budget in BUDGETS:
        libero_test, benchmark_test, family_test = defaultdict(list), defaultdict(list), defaultdict(list)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            count_r = budget // 4
            core = sample_balanced(source, budget - count_r, rng)
            extra = sample_balanced(remove_pairs(source, core), count_r, rng)
            common = np.vstack(list(core.values()))
            libre = fit(common, *extra.values())
            robo_mix = fit(common, *sample_balanced(by_family, count_r, rng).values())
            libero_test["libero_only"].append(check(libre, li, lt))
            libero_test["libero_and_roboeval"].append(check(robo_mix, li, lt))
            benchmark_test["spatial_and_object"].append(check(libre, ri, rt, True))
            for suite, name in ((SPATIAL, "spatial_only"), (OBJECT, "object_only")):
                single = fit(*sample_balanced(per_suite[suite], budget, rng).values())
                benchmark_test[name].append(check(single, ri, rt, True))
            family_test["libero_only"].append(check(libre, ri, rt, True))
            pooled = np.empty(len(ri))
            accept = np.empty(len(ri), dtype=bool)
            for task in by_family:
                pool = {family: pairs for family, pairs in by_family.items() if family != task}
                sampled = sample_balanced(pool, count_r, rng)
                model, threshold = fit(common, *sampled.values())
                included = rt == task
                pooled[included] = model.predict_proba(features[ri[included]])[:, 1]
                accept[included] = pooled[included] >= threshold
                if task == "LiftPot":
                    probe_score = model.predict_proba(px)[:, 1]
            result = metrics(pooled, labels[ri], rt, 0.5)
            result["pooled_auroc"] = None  # The four predictions come from different heads.
            result["balanced_accuracy"] = original.accuracy(accept, labels[ri])
            result["undo_pair_accuracy"] = float((probe_score[stay] > probe_score[release]).mean())
            family_test["libero_and_other_roboeval_families"].append(result)
        benchmark_test["frozen_robometer"].append({
            **metrics(base[ri], labels[ri], rt, base_threshold),
            "undo_pair_accuracy": float((probe_baseline[stay] > probe_baseline[release]).mean()),
        })
        output["libero_10"][str(budget)] = summarize(libero_test, ("libero_and_roboeval", "libero_only"))
        output["roboeval_held_benchmark"][str(budget)] = summarize(benchmark_test)
        output["roboeval_held_family"][str(budget)] = summarize(
            family_test, ("libero_and_other_roboeval_families", "libero_only")
        )
    output["design"] = {
        "roboeval_evaluation": "Fixed step 80, 48 rollouts. Within-family AUROC is defined for two families. The controlled undo probe uses seven valid LiftPot pairs and no intervention data in training.",
        "libero_evaluation": "Step 520 in 200 rollouts on LIBERO-10. Calibration uses only the existing separate LIBERO-Goal split.",
        "training": "Unchanged frozen Robometer-4B features and newly fitted logistic heads. Every sampled training episode contributes one positive and one negative checkpoint. Mixed training replaces one quarter of the LIBERO pairs with RoboEval pairs, preserving label counts and including all 20 LIBERO training tasks. RoboEval pairs use the earliest observed success and latest observed failure. Almost all RoboEval failures in this training pool precede success.",
        "training_draws_per_condition": len(SEEDS),
        "label_budgets_per_class": list(BUDGETS),
        "roboeval_pairs_with_natural_undo": int(sum(
            rr[i - len(lx)]["previously_reached"] for pairs in by_family.values() for i, _ in pairs
        )),
        "frozen_model_source_data_overlap_with_evaluation_unknown": True,
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
