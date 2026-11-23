"""Pre-declared early-exit STOP controller + RETRY, threshold tuned ONLY on training-side validation traces.
STOP: check every C steps before T0=520 (t = C, 2C, ... < 520); stop at the first check where k consecutive scores > thr
      (score of the current frame t = obs after t steps -> outcome tr[t-1]); else stop at 520 (outcome tr[519]).
      thr = argmax over candidate thresholds of val success-at-stop (source policy val traces, replayed rule);
      ties -> highest threshold (least intervention).  Primary: C=10, k=1.  Controls: k=2, C=50.
RETRY: held-out triples, accept attempt j if score(final frame 699) > thr_r, else reset; attempt 3 forced. Outcome = tr[-1]
      (as retry_compare.py). thr_r tuned on val triples (ties -> fewer attempts); also label-free q30/q50 of held-out scores.
usage: python stop_eval.py SCORER [SCORER...]   SCORER = head:<model> | vlm:<tag>:<key>
"""
import json, sys
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *

T0 = 520
_tr_cache = {}


def traces(policy, split):
    if (policy, split) in _tr_cache: return _tr_cache[(policy, split)]
    val = val_instances(); out = {}
    for e in episodes(policy, split):
        if split == "train" and e["task_id"] not in val: continue
        tr = trace(e)
        if tr is None: continue
        if split == "train":   # replayed trace must reproduce the logged labels
            s = int(tr.argmax()) + 1 if tr.any() else -1
            if s != e["first_success_step"] or bool(tr[-1]) != e["success_at_end"]: continue
        out[(e["task_id"], e["trial"])] = tr
    _tr_cache[(policy, split)] = out
    return out


def load_scores(spec):
    """-> {run: {(t,k): {frame: score}}}"""
    kind, rest = spec.split(":", 1)
    out = {}
    if kind == "head":
        d = json.loads((V / "scores" / f"{rest}.json").read_text())
        for run, eps in d.items():
            out[run] = {tuple(map(int, k.split("_"))): {int(f): v for f, v in s.items()} for k, s in eps.items()}
    else:
        tag, key = rest.split(":")
        for (pol, split), run in RUNS.items():
            dd = {}
            for f in (V / "vlm" / tag / run).glob("*.json"):
                t, k = map(int, f.stem.replace("task", "").split("_trial"))
                dd[(t, k)] = {int(fr): v[key] for fr, v in json.loads(f.read_text()).items()}
            out[run] = dd
    return out


def stop_one(sc, tr, thr, C, k):
    run_ = 0
    for t in range(C, T0, C):
        v = sc.get(t)
        if v is None: continue
        run_ = run_ + 1 if v > thr else 0
        if run_ >= k: return bool(tr[t - 1]), t
    return bool(tr[T0 - 1]), T0


def evaluate(S, TR, ids, thr, C, k):
    r = [stop_one(S[i], TR[i], thr, C, k) for i in ids]
    y = np.array([a for a, _ in r]); st = np.array([b for _, b in r]); base = np.array([TR[i][T0 - 1] for i in ids])
    return dict(succ=y.mean(), base=base.mean(), resc=int((y & ~base).sum()), spoil=int((~y & base).sum()),
                steps=st.mean(), early=(st < T0).mean(), n=len(ids))


def tune(S, TR, C, k):
    ids = [i for i in TR if i in S]
    vals = np.unique(np.concatenate([[v for t, v in S[i].items() if t < T0 and t % C == 0] for i in ids]))
    cands = np.concatenate([[np.inf], vals[::-1]]) if len(vals) < 3000 else np.concatenate([[np.inf], np.quantile(vals, np.linspace(1, 0, 2001))])
    best, bthr = -1, np.inf
    for thr in cands:                         # descending: first maximum = highest threshold among ties
        s = evaluate(S, TR, ids, thr, C, k)["succ"]
        if s > best + 1e-12: best, bthr = s, thr
    return bthr, best, len(ids)


def fixed_tuned(TRv, TRh):
    ids = list(TRv); fx = {T: np.mean([TRv[i][T - 1] for i in ids]) for T in range(50, 701, 10)}
    bT = max(fx, key=lambda T: (fx[T], -T)); hid = list(TRh)
    return bT, np.mean([TRh[i][bT - 1] for i in hid])


def oracle_grid(TR, ids, C):
    return np.mean([TR[i][next((t for t in range(C, T0 + 1, C) if TR[i][t - 1]), T0) - 1] for i in ids])


def retry(Sh, TRh, inst, thr):
    res, att = [], []
    for t in inst:
        for j in range(3):
            if Sh[(t, j)].get(699, -np.inf) > thr or j == 2: res.append(bool(TRh[(t, j)][-1])); att.append(j + 1); break
    return np.mean(res), np.mean(att)


def main():
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(s))
    for spec in sys.argv[1:]:
        S = load_scores(spec)
        P(f"\n### {spec}")
        for src in ("fastwam", "pi05"):
            if spec.startswith("head:") and not spec.split(":")[1].startswith(src) and not spec.split(":")[1].startswith("pooled"):
                continue
            Sv = S[RUNS[(src, "train")]]; TRv = traces(src, "train")
            for C, k in ((10, 1), (10, 2), (50, 1), (50, 2)):
                thr, vs, nv = tune(Sv, TRv, C, k)
                for tgt in ("fastwam", "pi05"):
                    Sh = S[RUNS[(tgt, "heldout")]]; TRh = traces(tgt, "heldout")
                    ids = sorted(i for i in TRh if i[1] == 0 and i in Sh)
                    r = evaluate(Sh, TRh, ids, thr, C, k)
                    tag = "PRIMARY" if (C, k) == (10, 1) else "control"
                    P(f"  thr from {src} val (n={nv}, val succ {vs:.3f}, thr {thr:.4g}) C={C} k={k} -> {tgt} held-out att1 n={r['n']}: "
                      f"stop {r['succ']:.3f} vs fixed520 {r['base']:.3f} ({100*(r['succ']-r['base']):+.1f} pts) rescues {r['resc']} spoiled {r['spoil']} "
                      f"mean steps {r['steps']:.0f} stopped-early {r['early']:.2f} [{tag}{'' if tgt == src else ', CROSS-POLICY'}]")
            # retry (source-policy thresholds; evaluate on both policies' held-out triples)
            fin_v = {i: s for i, s in Sv.items() if 699 in s}
            vinst = sorted({t for (t, k) in TRv if all((t, j) in TRv and (t, j) in fin_v for j in range(3))})
            vals = np.unique([fin_v[(t, j)][699] for t in vinst for j in range(3)])
            best, bthr = (-1, 9), np.inf
            for thr in np.concatenate([[np.inf], vals[::-1]]):
                s, a = retry(Sv, TRv, vinst, thr)
                if (s, -a) > best: best, bthr = (s, -a), thr
            for tgt in ("fastwam", "pi05"):
                Sh = S[RUNS[(tgt, "heldout")]]; TRh = traces(tgt, "heldout")
                inst = sorted({t for (t, k) in TRh if all((t, j) in TRh and (t, j) in Sh and 699 in Sh[(t, j)] for j in range(3))})
                first = np.mean([TRh[(t, 0)][-1] for t in inst]); orc = np.mean([max(TRh[(t, j)][-1] for j in range(3)) for t in inst])
                s, a = retry(Sh, TRh, inst, bthr)
                allv = np.array([Sh[(t, j)][699] for t in inst for j in range(3)])
                q = {qq: retry(Sh, TRh, inst, np.quantile(allv, qq)) for qq in (.3, .5)}
                P(f"  RETRY thr from {src} val ({len(vinst)} inst, thr {bthr:.4g}) -> {tgt} held-out {len(inst)} inst: first {first:.3f} oracle {orc:.3f} | "
                  f"val-tuned {s:.3f} ({a:.2f} att, {100*(s-first):+.1f}) | q30 {q[.3][0]:.3f} ({q[.3][1]:.2f}) | q50 {q[.5][0]:.3f} ({q[.5][1]:.2f})")
    return lines


def baselines():
    for p in ("fastwam", "pi05"):
        TRv, TRh = traces(p, "train"), traces(p, "heldout")
        ids = sorted(i for i in TRh if i[1] == 0)
        bT, fh = fixed_tuned(TRv, {i: TRh[i] for i in ids})
        print(f"[{p}] val traces {len(TRv)} | held-out att1 n={len(ids)}: fixed520 {np.mean([TRh[i][T0-1] for i in ids]):.3f} | "
              f"fixed T tuned on val ({bT}) {fh:.3f} | run to 700 {np.mean([TRh[i][-1] for i in ids]):.3f} | "
              f"oracle grid C=10 {oracle_grid(TRh, ids, 10):.3f} C=50 {oracle_grid(TRh, ids, 50):.3f} | once {np.mean([TRh[i].any() for i in ids]):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "baselines": baselines()
    else: main()
