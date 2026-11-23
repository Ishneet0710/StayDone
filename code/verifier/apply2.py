"""Apply the LOCKED cross-fitted rules (crossfit2/locked.json; deployed scorer = mean logit of the 5 fold heads) ONCE.
STOP sets: fresh (PRIMARY, never inspected), held-out attempts 2-3 (secondary), held-out attempt 1 (follow-up of the failed
original primary).  Both policies, own head + cross-policy (frozen head + rule).  Baselines on the same episodes: fixed 520,
fixed T selected on training traces, gripper-open+still heuristic (rule selected on training traces with the same Delta
procedure), check-cadence oracle.  Ablation heads (dense/main/prefix/trunc/endpoint) each with their own cross-fitted rule.
Also: false alarms per episode at the operating point; check-level AUROC vs time-only and within-time-bin AUROC;
combined STOP+RETRY controller on held-out triples; instance-clustered paired bootstrap (appendix).
usage: CUDA_VISIBLE_DEVICES=g python apply2.py [--sets fresh,heldout]"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from train_head import Head, auroc
import crossfit2 as CF
from crossfit2 import CHECKS, T0, first_fire, stop_apply, select, items_of, load, logits, retry_apply
OUT = V / "crossfit2"
LOCK = json.loads((OUT / "locked_v2.json").read_text())
ADD = LOCK["addendum"]
CANDS = ("main", "dense", "prefix", "trunc", "endpoint")


def fold_models(pol, cand):
    ms = []
    for f in range(5):
        ck = torch.load(V / "models" / f"cf2_{pol}_{cand}_fold{f}.pt"); m = Head().cuda(); m.load_state_dict(ck["state"]); ms.append(m.eval())
    return ms


def actions_of(e):
    z = np.load(e["npz"], allow_pickle=True)
    return z["actions_exec"] if "actions_exec" in z.files else z["actions"]


def grip_scores(D):
    S = {}
    for d in D:
        a = actions_of(d["e"]); s = {}
        for t in CHECKS:
            w = a[max(0, t - 10):t]
            s[t] = float(-np.linalg.norm(w[:, :3], axis=1).mean()) if (w[:, 6] < 0).all() else -1e9
        S[d["key"]] = s
    return S


def boot(rows, reps=2000, seed=0):
    """rows: list of (instance, delta_i). instance-clustered paired bootstrap of the mean delta (pts)"""
    by = {}
    for i, v in rows: by.setdefault(i, []).append(v)
    inst = list(by); n = sum(len(v) for v in by.values()); rng = np.random.default_rng(seed); out = []
    sums = np.array([sum(by[i]) for i in inst]); cnts = np.array([len(by[i]) for i in inst])
    for _ in range(reps):
        idx = rng.integers(len(inst), size=len(inst)); out.append(sums[idx].sum() / cnts[idx].sum())
    return 100 * np.percentile(out, 2.5), 100 * np.percentile(out, 97.5)


def stop_rows(S, D, rule, trials):
    rows = []
    for d in D:
        if d["tr"] is None or d["key"] not in S or d["key"][1] not in trials: continue
        tr = d["tr"]; sc = np.array([S[d["key"]][t] for t in CHECKS])
        j = len(CHECKS) if rule["k"] == 0 else int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0])
        t = CHECKS[j] if j < len(CHECKS) else T0
        fa = int(((sc > rule["thr"]) & ~np.array([tr[c - 1] for c in CHECKS])).sum()) if rule["k"] else 0
        rows.append(dict(inst=d["key"][0], y=bool(tr[t - 1]), b=bool(tr[T0 - 1]), t=t, fa=fa,
                         false_fire=bool(j < len(CHECKS) and not tr[t - 1])))
    return rows


def fmt(rows, boot_ci=True):
    y = np.array([r["y"] for r in rows]); b = np.array([r["b"] for r in rows]); n = len(rows)
    s = (f"n={n}: {100*y.mean():.1f} vs 520 {100*b.mean():.1f} ({100*(y.mean()-b.mean()):+.1f}; rescued {int((y&~b).sum())} spoiled {int((~y&b).sum())}; "
         f"steps {np.mean([r['t'] for r in rows]):.0f}; false fires {np.mean([r['false_fire'] for r in rows])*100:.1f}% of eps; "
         f"above-thr checks while not done {np.mean([r['fa'] for r in rows]):.2f}/ep)")
    ci = boot([(r["inst"], float(r["y"]) - float(r["b"])) for r in rows]) if boot_ci else None
    return s, ci


def check_auroc(S, D, trials):
    sc, y, t_ = [], [], []
    for d in D:
        if d["tr"] is None or d["key"] not in S or d["key"][1] not in trials: continue
        for t in CHECKS: sc.append(S[d["key"]][t]); y.append(int(d["tr"][t - 1])); t_.append(t)
    sc, y, t_ = map(np.array, (sc, y, t_))
    bins = [(10, 200), (200, 300), (300, 400), (400, 520)]
    wb = [auroc(sc[(t_ >= a) & (t_ < b)], y[(t_ >= a) & (t_ < b)]) for a, b in bins]
    wt = [auroc(t_[(t_ >= a) & (t_ < b)].astype(float), y[(t_ >= a) & (t_ < b)]) for a, b in bins]
    return (f"check AUROC {auroc(sc, y):.3f} (time-only {auroc(t_.astype(float), y):.3f}); within time bins head/time-only " +
            ", ".join(f"[{a},{b}) {v:.3f}/{w:.3f}" for (a, b), v, w in zip(bins, wb, wt)))


def main():
    sets = sys.argv[sys.argv.index("--sets") + 1].split(",") if "--sets" in sys.argv else ["heldout", "fresh"]
    L = []; P = lambda s: (print(s, flush=True), L.append(s))
    train = {p: load(p, "train") for p in ("fastwam", "pi05")}
    data = {(p, s): load(p, s) for p in ("fastwam", "pi05") for s in sets}
    data = {k: v for k, v in data.items() if v}
    # deployed scorers
    S = {}
    for src in ("fastwam", "pi05"):
        for cand in CANDS:
            ms = fold_models(src, cand)
            for (tgt, st), D in data.items():
                S[(src, cand, tgt, st)] = logits(ms, D, cand)
                json.dump({f"{k[0]}_{k[1]}": v for k, v in S[(src, cand, tgt, st)].items()}, open(OUT / f"deployed_{src}_{cand}_on_{tgt}_{st}.json", "w"))
    # baselines selected on training traces
    fixedT, grip_rule, grip_S = {}, {}, {}
    for p in ("fastwam", "pi05"):
        it = items_of(train[p], {d["key"]: 1 for d in train[p]})
        W = sum(w for _, _, w in it)
        fx = {T: sum(w * tr[T - 1] for _, tr, w in it) / W for T in range(50, 701, 10)}
        fixedT[p] = max(fx, key=lambda T: (fx[T], -abs(T - 520)))
        gS = grip_scores(train[p]); vals = np.array([v for s in gS.values() for v in s.values() if v > -1e8])
        grid = np.unique(np.quantile(vals, np.linspace(0.5, 1, 41)))
        grip_rule[p] = dict(k=ADD["gripper_rule"][p]["k"], thr=ADD["gripper_rule"][p]["thr"], sm_delta=select(gS, items_of(train[p], gS), grid)[0]["sm_delta"])
        for (tgt, st), D in data.items():
            if tgt == p: grip_S[(p, st)] = grip_scores(D)
        P(f"[{p}] training-trace baselines: fixed T* = {fixedT[p]} (train {100*fx[fixedT[p]]:.1f} vs 520 {100*fx[520]:.1f}); "
          f"gripper-open+still rule k={grip_rule[p]['k']} thr={grip_rule[p]['thr']:.4g} (train smoothed Delta {100*grip_rule[p]['sm_delta']:+.2f})")
    setdefs = [("fresh", {0}, "PRIMARY fresh set"), ("heldout", {1, 2}, "secondary: held-out attempts 2-3"), ("heldout", {0}, "follow-up: held-out attempt 1 (original failed primary; inspected)")]
    for st, trials, label in setdefs:
        if ("fastwam", st) not in data: continue
        P(f"\n## STOP — {label}")
        for tgt in ("fastwam", "pi05"):
            D = data[(tgt, st)]
            ids = [d for d in D if d["tr"] is not None and d["key"][1] in trials]
            if not ids: continue
            T = np.array([d["tr"] for d in ids])
            orc = np.mean([d["tr"][next((t for t in range(10, T0 + 1, 10) if d["tr"][t - 1]), T0) - 1] for d in ids])
            P(f"[{tgt}] n={len(ids)} fixed520 {100*T[:,519].mean():.1f} | fixed T*={fixedT[tgt]} (train-selected) {100*T[:,fixedT[tgt]-1].mean():.1f} | "
              f"run to 700 {100*T[:,-1].mean():.1f} | oracle early exit C=10 {100*orc:.1f} | once {100*T.any(1).mean():.1f}")
            ptT = {int(b): T for b, T in ADD["pertask_fixed_T"][tgt].items()}
            ptv = np.array([d["tr"][ptT[d["e"]["base"]] - 1] for d in ids])
            P(f"  per-task fixed T (locked, train-selected): {100*ptv.mean():.2f} ({100*(ptv.mean()-T[:,519].mean()):+.2f} vs 520; "
              f"rescued {int((ptv & ~T[:,519]).sum())} spoiled {int((~ptv & T[:,519]).sum())}; steps {np.mean([ptT[d['e']['base']] for d in ids]):.0f})")
            gr = stop_rows(grip_S[(tgt, st)], D, grip_rule[tgt], trials); s, ci = fmt(gr)
            grip_y = {r["inst"]: r["y"] for r in gr}
            P(f"  gripper-open+still heuristic: {s} [95% CI {ci[0]:+.1f},{ci[1]:+.1f}]")
            for src in ("fastwam", "pi05"):
                for cand in CANDS:
                    rule = LOCK[src]["all"][cand]["rule"]
                    rows = stop_rows(S[(src, cand, tgt, st)], D, rule, trials); s, ci = fmt(rows)
                    yy = np.array([r["y"] for r in rows])
                    s += (f" | UNROUNDED Δ vs 520 {100*(yy.mean()-np.mean([r['b'] for r in rows])):+.3f}; vs per-task T {100*(yy.mean()-ptv.mean()):+.2f}; "
                          f"vs gripper {100*(yy.mean()-np.mean([r['y'] for r in gr])):+.2f}") if len(rows) == len(ids) else ""
                    tag = ("LOCKED " if cand == LOCK[src]["candidate"] else "ablation ") + ("own" if src == tgt else "CROSS")
                    P(f"  head {src}/{cand} (k={rule['k']}, thr={rule['thr']}) [{tag}]: {s} [95% CI {ci[0]:+.1f},{ci[1]:+.1f}]")
                    if cand in ("main", "dense", "prefix", "trunc"):
                        P(f"      {check_auroc(S[(src, cand, tgt, st)], D, trials)}")
    # combined controller on held-out triples (rules locked separately)
    if ("fastwam", "heldout") in data:
        P("\n## Combined STOP+RETRY on held-out triples (stop when the locked STOP rule fires = accept; no fire by 520 -> reset; attempt 3 forced at 520)")
        for tgt in ("fastwam", "pi05"):
            D = data[(tgt, "heldout")]; src = tgt; cand = LOCK[src]["candidate"]; rule = LOCK[src]["all"][cand]["rule"]; Sx = S[(src, cand, tgt, "heldout")]
            byi = {}
            for d in D:
                if d["tr"] is not None: byi.setdefault(d["key"][0], {})[d["key"][1]] = d
            inst = [i for i, v in byi.items() if all(j in v for j in range(3))]
            import itertools
            res = {"comb": [], "first520": [], "steps": [], "att": []}
            for order in itertools.permutations(range(3)):
                for i in inst:
                    steps = 0
                    for a, j in enumerate(order):
                        d = byi[i][j]; sc = np.array([Sx[d["key"]][t] for t in CHECKS])
                        jj = len(CHECKS) if rule["k"] == 0 else int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0])
                        if jj < len(CHECKS): t = CHECKS[jj]; steps += t; out = d["tr"][t - 1]; break
                        steps += T0
                        if a == 2: out = d["tr"][T0 - 1]; break
                    res["comb"].append(out); res["steps"].append(steps); res["att"].append(a + 1); res["first520"].append(byi[i][order[0]]["tr"][T0 - 1])
            P(f"[{tgt}] {len(inst)} inst, order-averaged (6 orders): first attempt at 520 {100*np.mean(res['first520']):.1f} -> combined {100*np.mean(res['comb']):.1f} "
              f"({100*(np.mean(res['comb'])-np.mean(res['first520'])):+.1f}); mean attempts {np.mean(res['att']):.2f}, mean total steps {np.mean(res['steps']):.0f}")
    (OUT / f"apply_{'_'.join(sets)}.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main()
