"""Evaluate fixed rules, out-of-task fits and acceptance with a common held-success target."""
import argparse
import json
from pathlib import Path
from math import comb
import numpy as np

from holds import HERE, TARGETS
from study import load_rows, points, split_masks, standardize
from roboeval_timing import write_json, write_jsonl


def logit(x, y, use):
    """Small L2-regularized logistic baseline, only the intercept is unpenalized."""
    z = standardize(np.asarray(x, dtype=float), use)[0]
    z = np.column_stack((np.ones(len(z)), z))
    a, b = z[use], y[use]
    w = np.zeros(a.shape[1])
    reg = np.eye(len(w))
    reg[0,0] = 0.
    for _ in range(50):
        p = 1/(1+np.exp(-np.clip(a@w, -35, 35)))
        step = np.linalg.solve(a.T@(a*(p*(1-p))[:,None])+reg, a.T@(p-b)+reg@w)
        w -= step
        if np.max(np.abs(step)) < 1.e-8:
            break
    return z@w


def get_reward(root, pts, model):
    files = {}
    for line in (HERE/"scores.tsv").read_text().splitlines():
        name, _, job = line.split()
        if name != model:
            continue
        for f in (root/("sd850-scores-"+job)).glob("*.json"):
            row = json.loads(f.read_text())
            if row["tag"] != f.stem or row["model"] != name or f.stem in files:
                raise ValueError(f)
            files[f.stem] = row
    if len(files) != 240 or not all(files[p["tag"]]["split"] == p["split"] for p in pts):
        raise ValueError(f"Missing or mixed scores for {model} ({len(files)})")
    return np.array([files[p["tag"]]["scores"][str(p["frame"])][0] for p in pts])


def score_models(pts, omit, learned, reward):
    train, cal, ev = split_masks(pts, omit)
    m = np.array([p["motor"] for p in pts])
    y = np.array([p["held"] for p in pts])
    features = {"motor":m, "time":m[:,:2]}
    res = {}
    for name, scores in reward.items():
        res[name] = scores
        features["fit_"+name] = np.column_stack((m, scores))
    for name, x in features.items():
        res[name] = logit(x, y, train)
    if learned:
        fit = json.loads((learned/f"{omit or 'all'}.json").read_text())
        ii = np.flatnonzero(cal | ev)
        if (fit["omit"] != omit or fit["indices"] != ii.tolist() or
                fit["train_tags"] != sorted({p["tag"] for p,k in zip(pts,train) if k})):
            raise ValueError("Fit used unexpected splits")
        for name, logits in fit["scores"].items():
            if np.shape(logits) != (3, len(ii)):
                raise ValueError(name)
            res[name] = np.full(len(pts), np.nan)
            res[name][ii] = np.mean(logits, axis=0)
    for name, scores in res.items():
        if not np.isfinite(scores[cal|ev]).all():
            raise ValueError(name)
        yield name, {(p["tag"],p["t"]):float(v) for p,v,k in zip(pts,scores,cal|ev) if k}


def choose(row, scores, tau):
    for t in row["timeline"]:
        if scores.get((row["tag"],t),-np.inf) >= tau:
            return t
    return row["limit"]


def calibrate(rows, scores):
    # Optimize over observed decision changes. Every setting includes the deadline fallback.
    valid = [(scores[r["tag"],t], r["holds"][str(t)]["end"]) for r in rows for t in r["timeline"]
             if (r["tag"],t) in scores]
    x, y = map(np.asarray, zip(*valid))
    if len(np.unique(y)) != 2:
        raise ValueError("Calibration needs both labels")
    cutoffs = np.r_[np.nextafter(x.max(), np.inf), np.unique(x)[::-1]]
    def utility(c):
        decisions = [r["holds"][str(choose(r,scores,c))] for r in rows]
        return sum(d["end"] for d in decisions), -sum(d["steps"] for d in decisions)
    stop = float(max(cutoffs, key=utility))
    # Integer form proportional to balanced accuracy. Resolve ties toward fewer false accepts.
    acc = float(max(cutoffs, key=lambda c: int((x[y]>=c).sum())*int((~y).sum())
                    +int((x[~y]<c).sum())*int(y.sum())))
    return stop, acc


def outcome(r, t):
    b = r["holds"][str(t)]
    return dict(t=t, steps=b["steps"], success=b["end"], forced=b["forced_failure"],
                early=t<r["limit"] and not b["forced_failure"], all_hold=b["all_hold"],
                before_first="1" not in r["predicates"][:b["steps"]])


def record(r, method, t, scores=None, acc=None):
    pred = dict(tag=r["tag"],task=r["task"],method=method,**outcome(r,t))
    if scores is not None:
        for proposal in ("fixed","timer","guarded"):
            stop = r["rules"][proposal]
            s = scores.get((r["tag"],stop))
            target = outcome(r,stop)
            if s is None and stop >= 10 and not target["forced"]:
                raise ValueError(f"Missing score {r['tag']} at {stop}")
            pred[proposal] = dict(score=s, keep=s is not None and s>=acc,
                                  success=target["success"], forced=target["forced"],
                                  age=stop%10 if s is not None else None)
    return pred


def aggregate(results):
    by_method = {}
    for r in results:
        by_method.setdefault(r["method"], []).append(r)
    tables = {}
    for name, data in by_method.items():
        if len(data) != 64 or len({r["tag"] for r in data}) != 64:
            raise ValueError(name)
        tables[name] = {}
        for task in ["all", *TARGETS]:
            d = [r for r in data if task in ("all",r["task"])]
            item = dict(n=len(d), mean_steps=round(sum(r["steps"] for r in d)/len(d),2))
            for k in ("success","all_hold","early","forced","before_first"):
                item[k] = sum(r[k] for r in d)
            for key in ("fixed","timer","guarded"):
                if key in d[0]:
                    trials = [r[key] for r in d]
                    item[key] = dict(accepted=sum(x["keep"] for x in trials),
                                     successes=sum(x["success"] for x in trials),
                                     wrong_keeps=sum(x["keep"] and not x["success"] for x in trials),
                                     rejected_successes=sum(not x["keep"] and x["success"] for x in trials))
            tables[name][task] = item
    return tables


def paired(results, first, second):
    def get(k):
        ordered = sorted((r for r in results if r["method"] == k),key=lambda r:r["tag"])
        return [r["tag"] for r in ordered], np.array([int(r["success"]) for r in ordered]).reshape(4,16)
    ta, a = get(first)
    tb, b = get(second)
    if ta != tb:
        raise ValueError("Unmatched scenes")
    delta = a-b
    rng = np.random.default_rng(8500000)
    draws = np.stack([rng.choice(d,size=(10000,16)).mean(1) for d in delta]).mean(0)
    w, l = int((delta==1).sum()), int((delta==-1).sum())
    p = min(1., 2 * sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    return dict(wins=w,losses=l,gain_pp=100*float(delta.mean()),
                interval_pp=np.quantile(100*draws,[.025,.975]).tolist(),sign_test=p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-learned", action="store_true")
    parser.add_argument("--judges", nargs="*", default=["robometer","topreward"])
    args = parser.parse_args()
    rows = load_rows(args.runs)
    pts = list(points(rows))
    fresh = [r for r in rows if r["split"]=="fresh"]
    fits, result = {}, []
    for r in fresh:
        for name,t in r["rules"].items():
            result.append(record(r,name,t))
        possible = [t for t in r["timeline"] if r["holds"][str(t)]["end"]]
        result.append(record(r,"grid_oracle",min(possible,default=r["limit"])))
    learned = None
    if not args.no_learned:
        learned = args.runs/("sd850-learn-"+(HERE/"learn.id").read_text().strip())
        examples = json.loads((learned/"examples.json").read_text())
        if examples["points"] != pts and (len(examples["points"])!=len(pts) or any(
           {k:v for k,v in p.items() if k!="motor"}!={k:v for k,v in q.items() if k!="motor"}
           or not np.allclose(p["motor"],q["motor"]) for p,q in zip(examples["points"],pts))):
            raise ValueError("Different point ordering")
        if len(set(examples["camera_hash"].values()))!=240:
            raise ValueError("Repeated first image, inspect before aggregation")
    reward = {m:get_reward(args.runs,pts,m) for m in args.judges}
    for omit in [None, *TARGETS]:
        cal = [r for r in rows if r["split"]=="calibration" and r["task"]!=omit]
        ev = [r for r in fresh if omit is None or r["task"]==omit]
        group = "heldout" if omit else "seen"
        config = fits[omit or "all"] = {}
        def score_fraction(k):
            return round(sum(r["holds"][str(r["limit"]*k//10)]["end"] for r in cal)/len(cal),10)
        k = max((2,3,4,5,6,8,10),key=score_fraction)
        config["fraction"] = k/10
        for r in ev:
            result.append(record(r,group+"_fraction",r["limit"]*k//10))
        for name, scores in score_models(pts, omit, learned, reward):
            tau, acc = calibrate(cal, scores)
            config[name] = dict(stop=tau, accept=acc)
            for r in ev:
                result.append(record(r,group+"_"+name,choose(r,scores,tau),scores,acc))
    tables = aggregate(result)
    contrasts = [("fixed","timer"),("fixed","guarded"),("fixed","deadline")]
    if learned:
        for g in ("seen_","heldout_"):
            contrasts += [(g+"shared_held",g+"shared_now"),(g+"plus_held",g+"shared_held"),
                          (g+"shared_held","fixed"),(g+"shared_held",g+"motor")]
    stats = {a+" minus "+b:paired(result,a,b) for a,b in contrasts}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"comparison.json",dict(tables=tables,paired=stats,thresholds=fits))
    write_jsonl(out/"decisions.jsonl",result)
    for name, tab in tables.items():
        print(name, tab["all"]["success"], tab["all"]["mean_steps"],
              [tab[t]["success"] for t in TARGETS], tab["all"].get("fixed", ""))
    print(stats)


if __name__=="__main__":
    main()
