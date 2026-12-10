"""Stopping comparison with fine stops, matched-budget timers, a speed-success curve, extra scorers.

Train: frozen Robometer feature files (score.py / score_clips.py format) from --train dirs (rows with split=train).
Calibration / test: feature files from --calib / --test dirs (any split name is accepted; role is set by the dir).
Heads: L2-normalised features, LogisticRegression(C=10, max_iter=200) on y (goal_now) and on the hold label
(goal_after_hold), exactly as compare_hold_objective.py. Optional extra scores: --topreward DIR (per-rollout JSON
step -> {yn, margin}; readout yn) and --lora NAME=DIR (per-rollout prediction JSON rows with `lora`).
Stop rule: first checkpoint whose score >= threshold, else the deadline (last checkpoint). Thresholds come from
calibration only, matched to target mean stop fractions (primary 0.85; curve over --fractions).
Timers: deadline timer; for every method a score-free fixed-fraction timer whose fraction is chosen on calibration
to match that method's *test-free* calibration stop fraction, plus an oracle-free "same test budget" timer that
stops every test rollout at the checkpoint nearest the method's realised mean test stop fraction (reported as a
budget-matched reference, flagged as using the realised test budget).
Outputs JSON with per-method results, the curve, paired task-cluster intervals vs the after-hold head, and
per-rollout predictions.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--train", nargs="+", type=Path, required=True)
p.add_argument("--calib", nargs="+", type=Path, required=True)
p.add_argument("--test", nargs="+", type=Path, required=True)
p.add_argument("--calib-splits", nargs="+", default=["calibration"])
p.add_argument("--test-splits", nargs="+", default=["test", "target"])
p.add_argument("--topreward", nargs="*", type=Path, default=[])
p.add_argument("--lora", nargs="*", default=[], help="NAME=DIR")
p.add_argument("--fractions", nargs="+", type=float, default=[0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
p.add_argument("--primary", type=float, default=0.85)
p.add_argument("--train-label-override", default=None, help="ablation: only_done_to_failed | only_failed_to_done")
p.add_argument("--train-clips", type=int, default=0,
               help="use N training clips, split equally over --train dirs; whole rollouts, task round-robin, seed 1234")
p.add_argument("--bootstrap-train", type=int, default=0, help="refit heads on N rollout-bootstrap resamples")
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()


def load(dirs, splits):
    rows, feats = [], []
    for d in dirs:
        for path in sorted(d.glob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                rs = json.loads(str(data["rows"]))
                if rs and rs[0]["split"] in splits:
                    for r in rs:
                        r["_file"] = path.stem
                    rows += rs
                    feats.append(data["features"])
    m = np.vstack(feats)
    return rows, m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)


def hold_label(r):
    return int(r["hold_success"][str(r["step"])])


train_rows, Xtr = load(args.train, {"train"})
for i, r in enumerate(train_rows):
    r["_i"] = i
if args.train_clips:
    rng = np.random.default_rng(1234)
    keep = []
    for d in args.train:
        quota = args.train_clips // len(args.train)
        stems = {path.stem for path in d.glob("*.npz")}
        by_task = defaultdict(lambda: defaultdict(list))
        for i, r in enumerate(train_rows):
            if r["_file"] in stems:
                by_task[f'{r["suite"]}/{r["task_id"]}'][r["_file"]].append(i)
        queues = {t: [eps[k] for k in rng.permutation(sorted(eps))] for t, eps in sorted(by_task.items())}
        got = 0
        while got < quota and any(queues.values()):
            for t in list(queues):
                if queues[t] and got < quota:
                    ids = queues[t].pop(0)
                    keep += ids
                    got += len(ids)
        if got < quota:
            raise SystemExit(f"{d}: only {got} training clips, need {quota}")
    keep = np.array(sorted(keep))
    train_rows, Xtr = [train_rows[i] for i in keep], Xtr[keep]
cal_rows, Xcal = load(args.calib, set(args.calib_splits))
test_rows, Xte = load(args.test, set(args.test_splits))
ytr_now = np.array([r["y"] for r in train_rows])
ytr_hold = np.array([hold_label(r) for r in train_rows])
if args.train_label_override == "only_done_to_failed":   # goal-now labels, flip only done->failed clips
    ytr_hold = np.where((ytr_now == 1) & (ytr_hold == 0), 0, ytr_now)
elif args.train_label_override == "only_failed_to_done":
    ytr_hold = np.where((ytr_now == 0) & (ytr_hold == 1), 1, ytr_now)


def episodes(rows):
    eps = defaultdict(list)
    for i, r in enumerate(rows):
        eps[(r["suite"], r["task_id"], r["attempt"], r["_file"])].append(i)
    out = []
    for key, ids in sorted(eps.items(), key=lambda kv: str(kv[0])):
        ids = sorted(ids, key=lambda i: rows[i]["step"])
        out.append((f'{key[0]}/{key[1]}', np.array(ids)))
    return out


cal_eps, test_eps = episodes(cal_rows), episodes(test_rows)


def extra_scores(rows):
    out = {}
    for d in args.topreward:
        name = "topreward_yn"
        vals = np.full(len(rows), np.nan)
        cache = {}
        for i, r in enumerate(rows):
            f = d / f'{r["_file"]}.json'
            if f not in cache:
                cache[f] = json.loads(f.read_text()) if f.exists() else None
            if cache[f] and str(r["step"]) in cache[f]:
                vals[i] = cache[f][str(r["step"])]["yn"]
        out[name] = vals
    for spec in args.lora:
        name, d = spec.split("=")
        vals = np.full(len(rows), np.nan)
        preds = {}
        for f in Path(d).glob("*.json"):
            stem = f.stem.split("__", 1)[1]
            for pr in json.loads(f.read_text()):
                preds[(stem, pr["step"])] = pr["lora"]
        for i, r in enumerate(rows):
            vals[i] = preds.get((r["_file"], r["step"]), np.nan)
        out[name] = vals
    return out


def fit_heads(idx=None):
    sel = np.arange(len(train_rows)) if idx is None else idx
    s_cal, s_te = {}, {}
    for name, y in (("goal_now", ytr_now), ("goal_after_hold", ytr_hold)):
        head = LogisticRegression(C=10, max_iter=200).fit(Xtr[sel], y[sel])
        s_cal[name] = head.predict_proba(Xcal)[:, 1]
        s_te[name] = head.predict_proba(Xte)[:, 1]
    return s_cal, s_te


def stop(scores, rows, eps, threshold):
    picked = []
    for _, ids in eps:
        acc = np.flatnonzero(scores[ids] >= threshold)
        picked.append(ids[acc[0]] if acc.size else ids[-1])
    picked = np.array(picked)
    steps = np.array([rows[i]["step"] for i in picked], dtype=float)
    dl = np.array([rows[ids[-1]]["step"] for _, ids in eps], dtype=float)
    succ = np.array([hold_label(rows[i]) for i in picked])
    return steps, dl, succ, picked


def calibrate(scores, target):
    cands = sorted({float(scores[i]) for _, ids in cal_eps for i in ids[:-1] if np.isfinite(scores[i])})
    best = None
    for th in [*cands, np.inf]:
        st, dl, _, _ = stop(scores, cal_rows, cal_eps, th)
        f = float((st / dl).mean())
        c = (abs(f - target), -f, th)
        if best is None or c < best:
            best = c
    return best[2], -best[1]


def fraction_timer(rows, eps, frac):
    picked = []
    for _, ids in eps:
        fr = np.array([rows[i]["step"] for i in ids]) / rows[ids[-1]]["step"]
        picked.append(ids[int(np.argmin(np.abs(fr - frac)))])
    picked = np.array(picked)
    steps = np.array([rows[i]["step"] for i in picked], dtype=float)
    dl = np.array([rows[ids[-1]]["step"] for _, ids in eps], dtype=float)
    return steps, dl, np.array([hold_label(rows[i]) for i in picked]), picked


def summarize(steps, dl, succ, picked, rows, eps):
    early = steps < dl
    # false reject: ran to the deadline although an earlier checkpoint would have held after the hold
    fr = [bool(not e and any(hold_label(rows[i]) for i in ids[:-1])) for e, (_, ids) in zip(early, eps)]
    return dict(mean_steps=float(steps.mean()), mean_stop_fraction=float((steps / dl).mean()),
                hold_success=float(succ.mean()), early_stops=int(early.sum()),
                early_false_accepts=int((early & (succ == 0)).sum()), false_rejects=int(np.sum(fr)))


def paired(a, b, task_ids):
    v = a.astype(float) - b
    by = np.array([v[task_ids == t].mean() for t in np.unique(task_ids)])
    draws = np.random.default_rng(214).choice(by, size=(20000, len(by))).mean(1)
    return {"mean": float(by.mean()), "interval_95": np.percentile(draws, [2.5, 97.5]).tolist()}


def evaluate(s_cal, s_te):
    task_ids = np.array([t for t, _ in test_eps])
    res, curve, outcomes = {}, defaultdict(list), {}
    st, dl, sc, pk = fraction_timer(test_rows, test_eps, 1.0)
    res["deadline_timer"] = summarize(st, dl, sc, pk, test_rows, test_eps)
    outcomes["deadline_timer"] = (st, sc, pk)
    hold_te = np.array([hold_label(r) for r in test_rows])
    for name in s_te:
        if np.isnan(s_te[name]).any() or np.isnan(s_cal[name]).any():
            res[name] = {"skipped": "missing scores", "missing_test": int(np.isnan(s_te[name]).sum()),
                         "missing_calibration": int(np.isnan(s_cal[name]).sum())}
            continue
        for frac in args.fractions:
            th, cal_frac = calibrate(s_cal[name], frac)
            st, dl, sc, pk = stop(s_te[name], test_rows, test_eps, th)
            r = summarize(st, dl, sc, pk, test_rows, test_eps)
            r.update(target=frac, calibration_stop_fraction=cal_frac, threshold=None if not np.isfinite(th) else float(th))
            # calibration-chosen score-free timer at the same calibration budget
            tst, tdl, tsc, tpk = fraction_timer(test_rows, test_eps, cal_frac)
            r["timer_at_calibration_budget"] = summarize(tst, tdl, tsc, tpk, test_rows, test_eps)
            # timer at the realised test budget (budget-matched reference)
            mst, mdl, msc, mpk = fraction_timer(test_rows, test_eps, r["mean_stop_fraction"])
            r["timer_at_same_test_budget"] = summarize(mst, mdl, msc, mpk, test_rows, test_eps)
            r["paired_vs_timer_at_same_test_budget"] = {"hold_success": paired(sc, msc, task_ids), "steps": paired(st, mst, task_ids)}
            curve[name].append(r)
            if abs(frac - args.primary) < 1e-9:
                res[name] = r
                outcomes[name] = (st, sc, pk)
                ok = np.isfinite(s_te[name])
                res[name]["checkpoint_auroc_hold"] = float(roc_auc_score(hold_te[ok], s_te[name][ok])) if len(set(hold_te)) == 2 else None
    ref = outcomes.get("goal_after_hold")
    pairs = {}
    if ref is not None:
        for name, (st, sc, _) in outcomes.items():
            if name != "goal_after_hold":
                pairs[name] = {"hold_success": paired(ref[1], sc, task_ids), "mean_steps": paired(ref[0], st, task_ids)}
    return res, dict(curve), pairs, outcomes


s_cal, s_te = fit_heads()
s_cal["robometer"] = np.array([r["baseline"] for r in cal_rows])
s_te["robometer"] = np.array([r["baseline"] for r in test_rows])
for k, v in extra_scores(cal_rows).items():
    s_cal[k] = v
for k, v in extra_scores(test_rows).items():
    s_te[k] = v
res, curve, pairs, outcomes = evaluate(s_cal, s_te)
report = dict(
    train_dirs=[str(d) for d in args.train], calib_dirs=[str(d) for d in args.calib], test_dirs=[str(d) for d in args.test],
    train_label_override=args.train_label_override,
    counts=dict(train_clips=len(train_rows), train_disagreements=int((ytr_now != ytr_hold).sum()),
                train_rollouts=len(episodes(train_rows)), calibration_rollouts=len(cal_eps), test_rollouts=len(test_eps),
                calibration_tasks=len({t for t, _ in cal_eps}), test_tasks=len({t for t, _ in test_eps}),
                test_checkpoints_per_rollout=float(np.mean([len(ids) for _, ids in test_eps]))),
    primary_target_fraction=args.primary, test=res, curve=curve, paired_after_hold_minus_reference=pairs,
    per_rollout={name: [dict(rollout=test_rows[int(i)]["_file"], task=t, stop=int(s), hold_success=int(c))
                        for (t, _), s, c, i in zip(test_eps, st, sc, pk)] for name, (st, sc, pk) in outcomes.items()},
)
if args.bootstrap_train:
    rng = np.random.default_rng(7)
    tr_eps = episodes(train_rows)
    boots = defaultdict(list)
    for _ in range(args.bootstrap_train):
        pick = rng.integers(0, len(tr_eps), len(tr_eps))
        idx = np.concatenate([tr_eps[j][1] for j in pick])
        bc, bt = fit_heads(idx)
        for name in bc:
            th, _ = calibrate(bc[name], args.primary)
            st, dl, sc, pk = stop(bt[name], test_rows, test_eps, th)
            boots[name].append(summarize(st, dl, sc, pk, test_rows, test_eps))
        d = np.array([b["hold_success"] for b in boots["goal_after_hold"]][-1:]) - np.array([b["hold_success"] for b in boots["goal_now"]][-1:])
        boots["diff_hold_success"].append(float(d[0]))
    report["bootstrap_train"] = {name: {k: [float(np.percentile([b[k] for b in v], q)) for q in (2.5, 50, 97.5)]
                                        for k in ("hold_success", "mean_steps", "early_false_accepts")}
                                 for name, v in boots.items() if name != "diff_hold_success"}
    report["bootstrap_train"]["after_hold_minus_goal_now_hold_success"] = [float(np.percentile(boots["diff_hold_success"], q)) for q in (2.5, 50, 97.5)]
    report["bootstrap_train"]["n"] = args.bootstrap_train
args.out.write_text(json.dumps(report, indent=1, allow_nan=False))
for name, r in res.items():
    if "skipped" in r:
        print(name, r)
        continue
    print(f'{name:28s} stop {r["mean_steps"]:6.1f} ({r["mean_stop_fraction"]:.2f}) success {r["hold_success"]:.3f} '
          f'early {r["early_stops"]:4d} earlyFA {r["early_false_accepts"]:3d} FR {r["false_rejects"]:3d}'
          + (f' | timer@same budget {r["timer_at_same_test_budget"]["hold_success"]:.3f}' if "timer_at_same_test_budget" in r else ""))
for name, pr in pairs.items():
    print("after_hold -", name, pr["hold_success"], pr["mean_steps"])
