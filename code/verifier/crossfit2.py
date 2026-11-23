"""Cross-fitted STOP / RETRY rule selection, v2 (lead + R7, 22 Nov). Training half only; held-out / fresh never used here.
- Folds: 5 groups of the 353 training instances (stratified by base task; verifier/crossfit/folds.json); all attempts of an
  instance stay together. Traces = open-loop action replay of the logged rollouts, kept only if they reproduce the logged
  first_success_step and success_at_end.
- Two head candidates (same architecture/optimizer as train_head.py, 30 epochs, one run per fold):
    main  : sparse labels (exact first-success frame +, final frame = success_at_end, pre-success -, never-success -, cap 8 neg/ep)
    dense : EVERY stored check frame (0,10,..,690,699) labelled by the per-step flag (tr[t-1]); needs traces.
- OOF score of an episode = logit of the head trained without its instance's fold. Deployed scorer = MEAN of the 5 fold heads'
  logits (same scale family as OOF).
- STOP rule family: checks every C=10 steps before 520; stop at the first run of k in {1,2,3,4} consecutive logits > thr, else 520.
  thr on a logit grid (-6..12 step 0.25) + "never stop". Objective Delta = (rescued - spoiled)/n replayed on OOF training
  trajectories (all 3 attempts, each instance weighted equally). Pre-declared tie-break / broad-region preference: maximise the
  5-point moving average of Delta along the threshold grid (within k); ties -> larger k, then higher thr. If the best smoothed
  Delta <= 0 -> never stop. Candidate (main vs dense) = higher smoothed OOF Delta at its chosen rule.
- Nested-CV forecast: for each fold f, rerun the selection on the other 4 folds' OOF episodes, apply to fold f, pool.
- RETRY: accept if final-frame (699) logit > thr_r (same grid), reset otherwise, 3rd attempt forced; thr_r maximises OOF retry
  success on training triples; ties -> fewer attempts.
usage: CUDA_VISIBLE_DEVICES=g python crossfit2.py   -> verifier/crossfit2/{locked.json, oof_*.json, log.txt}, models/cf2_*.pt"""
import json, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from train_head import Head, samples
torch.set_num_threads(4)
T0, C = 520, 10
CHECKS = list(range(C, T0, C))
GRID = np.arange(-6, 12.001, 0.25)
OUT = V / "crossfit2"; OUT.mkdir(exist_ok=True)
FOLDS = json.loads((V / "crossfit" / "folds.json").read_text())


def valid_trace(e):
    tr = trace(e)
    if tr is None: return None
    if "first_success_step" in e:
        s = int(tr.argmax()) + 1 if tr.any() else -1
        if s != e["first_success_step"] or bool(tr[-1]) != e["success_at_end"]: return None
    return tr


def load(pol, split, need_train=False):
    D = []
    for e in episodes(pol, split):
        fp = V / "feats" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz"
        if not fp.exists(): continue
        z = np.load(fp); pos = {int(i): k for k, i in enumerate(z["idx"])}; f = z["feat"]
        d = dict(e=e, key=(e["task_id"], e["trial"]), tr=valid_trace(e), F=f, pos=pos)
        sc_frames = [t for t in CHECKS + [699] if t in pos]
        d["sf"] = np.array(sc_frames); d["sX"] = f[[pos[t] for t in sc_frames]]
        if need_train:
            rng = np.random.default_rng([e["task_id"], e["trial"]])
            sm = [(j, y) for j, y in samples(e, "main", rng) if j in pos]
            d["mX"] = f[[pos[j] for j, _ in sm]]; d["mY"] = np.array([y for _, y in sm], np.float32)
            rng = np.random.default_rng([e["task_id"], e["trial"]])
            st = [(j, y) for j, y in samples(e, "truncated", rng) if j in pos]
            d["tX"] = f[[pos[j] for j, _ in st]] if st else None; d["tY"] = np.array([y for _, y in st], np.float32)
            if 699 in pos: d["eX"] = f[[pos[699]]]; d["eY"] = np.array([float(e["success_at_end"])], np.float32)
            d["pX"] = np.stack([prefix_feat(d, j) for j, _ in sm]) if sm else None
            if d["tr"] is not None:
                fr = [t for t in list(range(0, 700, 10)) + [699] if t in pos]
                d["dX"] = f[[pos[t] for t in fr]]; d["dY"] = np.array([0.0 if t == 0 else float(d["tr"][t - 1]) for t in fr], np.float32)
        D.append(d)
    return D


def prefix_feat(d, t):
    """representation ablation: WHOLE-PREFIX summary = mean of the tokens of 16 uniformly sampled stored frames in [0, t]"""
    fr = sorted({j for j in d["pos"] if j <= t and (j % 10 == 0 or j == t)})
    if len(fr) > 16: fr = [fr[int(round(x))] for x in np.linspace(0, len(fr) - 1, 16)]
    return d["F"][[d["pos"][j] for j in fr]].astype(np.float32).mean(0).astype(np.float16)


def train(D, cand, epochs=30, seed=0):
    torch.manual_seed(seed)
    xs, ys, bs = [], [], []
    for d in D:
        X, Y = {"main": (d.get("mX"), d.get("mY")), "dense": (d.get("dX"), d.get("dY")), "prefix": (d.get("pX"), d.get("mY")), "trunc": (d.get("tX"), d.get("tY")), "endpoint": (d.get("eX"), d.get("eY"))}[cand]
        if X is None: continue
        xs.append(X); ys.append(Y); bs.append(np.full(len(Y), d["e"]["base"]))
    X = torch.tensor(np.concatenate(xs)); Y = torch.tensor(np.concatenate(ys)); B = torch.tensor(np.concatenate(bs))
    m = Head().cuda(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    n = len(Y); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * ((n + 255) // 256))
    for ep in range(epochs):
        perm = torch.randperm(n); m.train()
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = F.binary_cross_entropy_with_logits(m(X[idx].cuda(), B[idx].cuda()), Y[idx].cuda())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m.eval(), n, float(Y.mean())


@torch.no_grad()
def logits(models, D, cand="main"):
    out = {}
    for d in D:
        x = torch.tensor(d["sX"] if cand != "prefix" else np.stack([prefix_feat(d, int(t)) for t in d["sf"]])).cuda(); b = torch.full((len(d["sf"]),), d["e"]["base"]).cuda()
        lg = torch.stack([m(x, b) for m in models]).mean(0).cpu().numpy()
        out[d["key"]] = {int(t): float(v) for t, v in zip(d["sf"], lg)}
    return out


def first_fire(sc, k, grid):
    """sc: logits at CHECKS. returns index into CHECKS of first stop for every thr in grid (len(CHECKS) = no stop)"""
    mw = np.array([sc[j - k + 1:j + 1].min() if j >= k - 1 else -np.inf for j in range(len(sc))])
    fire = mw[None, :] > grid[:, None]
    return np.where(fire.any(1), fire.argmax(1), len(sc))


def delta_table(S, items, k, grid=None):
    GRID_ = GRID if grid is None else grid
    """items: list of (key, tr, weight). returns Delta per thr (weighted), plus rescued/spoiled counts"""
    tot = np.zeros(len(GRID_)); W = 0
    for key, tr, w in items:
        sc = np.array([S[key][t] for t in CHECKS]); y = np.array([tr[t - 1] for t in CHECKS] + [tr[T0 - 1]], float)
        tot += w * (y[first_fire(sc, k, GRID_)] - y[-1]); W += w
    return tot / W


def select(S, items, grid=None):
    GRID_ = GRID if grid is None else grid
    best = None; per_k = {}
    for k in (1, 2, 3, 4):
        d = delta_table(S, items, k, GRID_); sm = np.convolve(np.pad(d, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        per_k[k] = (d, sm)
        for j in range(len(GRID_)):
            cand = (round(sm[j], 12), k, GRID_[j])
            if best is None or cand > best: best = cand
    if best[0] <= 0: return dict(k=0, thr=float("inf"), sm_delta=0.0, raw_delta=0.0), per_k
    k, thr = best[1], best[2]; j = int(np.where(GRID_ == thr)[0][0])
    return dict(k=int(k), thr=float(thr), sm_delta=float(best[0]), raw_delta=float(per_k[k][0][j])), per_k


def items_of(D, S, keep=lambda d: True):
    cnt = {}
    for d in D:
        if d["tr"] is not None and d["key"] in S and keep(d): cnt[d["key"][0]] = cnt.get(d["key"][0], 0) + 1
    return [(d["key"], d["tr"], 1.0 / cnt[d["key"][0]]) for d in D if d["tr"] is not None and d["key"] in S and keep(d)]


def stop_apply(S, D, rule, trials=None):
    rs = []
    for d in D:
        if d["tr"] is None or d["key"] not in S or (trials is not None and d["key"][1] not in trials): continue
        tr = d["tr"]; sc = np.array([S[d["key"]][t] for t in CHECKS])
        if rule["k"] == 0: j = len(CHECKS)
        else: j = int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0])
        t = CHECKS[j] if j < len(CHECKS) else T0
        rs.append((bool(tr[t - 1]), bool(tr[T0 - 1]), t))
    y = np.array([a for a, _, _ in rs]); b = np.array([c for _, c, _ in rs]); st = np.array([c for _, _, c in rs])
    return dict(n=len(rs), succ=y.mean(), base=b.mean(), resc=int((y & ~b).sum()), spoil=int((~y & b).sum()), steps=st.mean(), early=(st < T0).mean())


def retry_apply(S, D, thr):
    byi = {}
    for d in D:
        if d["tr"] is not None and d["key"] in S: byi.setdefault(d["key"][0], {})[d["key"][1]] = d
    inst = [i for i, v in byi.items() if all(j in v for j in range(3))]
    res, att = [], []
    for i in inst:
        for j in range(3):
            if S[(i, j)][699] > thr or j == 2: res.append(bool(byi[i][j]["tr"][-1])); att.append(j + 1); break
    first = np.mean([byi[i][0]["tr"][-1] for i in inst]); orc = np.mean([max(byi[i][j]["tr"][-1] for j in range(3)) for i in inst])
    return dict(n=len(inst), succ=float(np.mean(res)), att=float(np.mean(att)), first=float(first), oracle=float(orc))


def select_retry(S, D):
    best, bthr = None, np.inf
    for thr in np.concatenate([[np.inf], GRID[::-1]]):
        r = retry_apply(S, D, thr); c = (round(r["succ"], 12), -r["att"])
        if best is None or c > best: best, bthr = c, thr
    return float(bthr)


def runlengths(S, D, thr):
    """(i) true-success runs (in checks) that end before 520 (undone); (ii) above-thr runs while not done, on episodes succeeding at 520"""
    true_runs, false_runs = [], []
    for d in D:
        if d["tr"] is None or d["key"] not in S: continue
        tr = d["tr"]; y = [bool(tr[t - 1]) for t in CHECKS]; sc = [S[d["key"]][t] for t in CHECKS]
        r = 0
        for j, v in enumerate(y):
            if v: r += 1
            else:
                if r: true_runs.append(r)
                r = 0
        if tr[T0 - 1]:
            r = 0
            for j in range(len(CHECKS)):
                if sc[j] > thr and not y[j]: r += 1
                else:
                    if r: false_runs.append(r)
                    r = 0
            if r: false_runs.append(r)
    h = lambda a: {f"{x}": int(sum(1 for v in a if (v == x if x < 5 else v >= 5))) for x in (1, 2, 3, 4, 5)}
    return dict(undone_true_runs=h(true_runs), false_high_runs_on_520_successes=h(false_runs))


def main():
    L = []; P = lambda s: (print(s, flush=True), L.append(s))
    locked = {}
    for pol in ("fastwam", "pi05"):
        D = load(pol, "train", need_train=True)
        P(f"\n[{pol}] training episodes {len(D)}, with valid traces {sum(d['tr'] is not None for d in D)}")
        res = {}
        for cand in ("main", "dense", "prefix", "trunc", "endpoint"):
            oof, models = {}, []
            for f in range(5):
                tr_ = [d for d in D if FOLDS[str(d["key"][0])] != f]; te = [d for d in D if FOLDS[str(d["key"][0])] == f]
                m, n, pr = train(tr_, cand); models.append(m); oof.update(logits([m], te, cand))
                torch.save(dict(state=m.state_dict(), policy=pol, cand=cand, fold=f), V / "models" / f"cf2_{pol}_{cand}_fold{f}.pt")
                P(f"  [{cand}] fold {f}: {n} train samples (pos rate {pr:.2f}), {len(te)} OOF episodes")
            json.dump({f"{k[0]}_{k[1]}": v for k, v in oof.items()}, open(OUT / f"oof_{pol}_{cand}.json", "w"))
            items = items_of(D, oof)
            rule, per_k = select(oof, items)
            best_k = {k: (float(GRID[int(np.argmax(per_k[k][1]))]), float(per_k[k][1].max()), float(per_k[k][0].max())) for k in per_k}
            P(f"  [{cand}] OOF Delta (all attempts, instance-weighted, n={len(items)}): chosen k={rule['k']} thr={rule['thr']} "
              f"smoothed {100*rule['sm_delta']:+.2f} raw {100*rule['raw_delta']:+.2f} pts | per k (thr, smoothed, raw max): "
              + "; ".join(f"k={k}: {v[0]:.2f}, {100*v[1]:+.2f}, {100*v[2]:+.2f}" for k, v in best_k.items()))
            a1 = stop_apply(oof, D, rule, trials={0}); al = stop_apply(oof, D, rule)
            P(f"  [{cand}] OOF replay of chosen rule: attempt 1 {a1['succ']:.3f} vs 520 {a1['base']:.3f} ({100*(a1['succ']-a1['base']):+.1f}; {a1['resc']}/{a1['spoil']}; n={a1['n']}) | "
              f"all attempts {al['succ']:.3f} vs {al['base']:.3f} ({100*(al['succ']-al['base']):+.1f}; {al['resc']}/{al['spoil']}; n={al['n']}; steps {al['steps']:.0f})")
            # per-fold contributions
            fc = []
            for f in range(5):
                r = stop_apply(oof, [d for d in D if FOLDS[str(d['key'][0])] == f], rule); fc.append(f"{100*(r['succ']-r['base']):+.1f}")
            P(f"  [{cand}] per-fold Delta of chosen rule: {', '.join(fc)}")
            # nested-CV forecast
            nest = []
            for f in range(5):
                inner = items_of(D, oof, lambda d, f=f: FOLDS[str(d['key'][0])] != f)
                r_in, _ = select(oof, inner)
                r = stop_apply(oof, [d for d in D if FOLDS[str(d['key'][0])] == f], r_in)
                r1 = stop_apply(oof, [d for d in D if FOLDS[str(d['key'][0])] == f], r_in, trials={0})
                nest.append((r, r1, r_in))
            nd = sum(r["resc"] - r["spoil"] for r, _, _ in nest) / sum(r["n"] for r, _, _ in nest)
            nd1 = sum(r1["resc"] - r1["spoil"] for _, r1, _ in nest) / sum(r1["n"] for _, r1, _ in nest)
            P(f"  [{cand}] nested-CV forecast Delta: all attempts {100*nd:+.2f} pts, attempt 1 {100*nd1:+.2f} pts; inner rules "
              + ", ".join(f"k={r_in['k']}/thr={r_in['thr']}" for _, _, r_in in nest))
            thr_r = select_retry(oof, D); rr = retry_apply(oof, D, thr_r)
            P(f"  [{cand}] RETRY thr={thr_r} OOF: {rr['succ']:.3f} at {rr['att']:.2f} att (first {rr['first']:.3f}, oracle {rr['oracle']:.3f}, {rr['n']} inst)")
            P(f"  [{cand}] run lengths (checks) at chosen thr: {json.dumps(runlengths(oof, D, rule['thr'] if rule['k'] else 99))}")
            res[cand] = dict(rule=rule, retry_thr=thr_r, nested_delta=nd, nested_delta_att1=nd1, oof_retry=rr)
        pick = max(("main", "dense"), key=lambda c: (res[c]["rule"]["sm_delta"], c == "dense"))   # prefix = ablation only
        locked[pol] = dict(candidate=pick, **res[pick], all=res)
        P(f"[{pol}] LOCKED: candidate={pick}, STOP k={res[pick]['rule']['k']} thr(logit)={res[pick]['rule']['thr']}, RETRY thr(logit)={res[pick]['retry_thr']}")
    json.dump(locked, open(OUT / "locked.json", "w"), indent=1, default=float)
    (OUT / "log.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main()
