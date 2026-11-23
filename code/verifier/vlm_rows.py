"""Last-image VLM-32B control rows (Qwen3-VL-32B = TOPReward's backbone; yes/no margin on the CURRENT agentview frame only).
Training-side calibration exactly like the verifier: STOP rule (C=10, k 1..4, never-stop, smoothed Delta over a score grid of 61
quantiles) selected on ALL training trajectories (replayed traces, instance-weighted); RETRY threshold selected on the 353 training
triples (order-averaged success, ties fewer attempts) at the same horizon. Applied once to fresh (STOP att 1; RETRY triples) and
held-out (STOP att 2-3; RETRY triples)."""
import json, sys
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from crossfit2 import select, items_of, CHECKS, first_fire, valid_trace
from retry_matched import run_retry, pick, boot


def vl(pol, split):
    d = {}
    for f in (V / "vlm" / "yn32" / RUNS[(pol, split)]).glob("*.json"):
        t, k = map(int, f.stem.replace("task", "").split("_trial")); d[(t, k)] = {int(a): b["yn_any"] for a, b in json.loads(f.read_text()).items()}
    return d


def traces_of(pol, split):
    out = {}
    for e in episodes(pol, split):
        tr = valid_trace(e) if split == "train" else trace(e)
        if tr is not None: out[(e["task_id"], e["trial"])] = tr
    return out


for pol in ("fastwam", "pi05"):
    Str, TRt = vl(pol, "train"), traces_of(pol, "train")
    D = [dict(key=k, tr=TRt[k]) for k in TRt if k in Str and all(t in Str[k] for t in CHECKS)]
    vals = np.concatenate([[Str[d["key"]][t] for t in CHECKS] for d in D])
    grid = np.unique(np.quantile(vals, np.linspace(0.5, 1, 61)))
    rule, _ = select(Str, items_of([dict(d, e=None) for d in D], Str), grid)
    print(f"\n[{pol}] last-image VLM-32B STOP rule from {len(D)} training trajectories: k={rule['k']} thr={rule['thr']:.3f} (train smoothed Delta {100*rule['sm_delta']:+.2f})")
    for split, trials, lab in (("fresh", {0}, "fresh att 1"), ("heldout", {1, 2}, "held-out att 2-3")):
        S, TR = vl(pol, split), traces_of(pol, split); rows = []
        for k, tr in TR.items():
            if k[1] not in trials or k not in S or not all(t in S[k] for t in CHECKS): continue
            sc = np.array([S[k][t] for t in CHECKS])
            j = len(CHECKS) if rule["k"] == 0 else int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0]); t = CHECKS[j] if j < len(CHECKS) else 520
            rows.append((bool(tr[t - 1]), bool(tr[519]), t))
        y = np.array([a for a, _, _ in rows]); b = np.array([c for _, c, _ in rows])
        print(f"  STOP {lab} n={len(rows)}: {100*y.mean():.2f} vs 520 {100*b.mean():.2f} ({100*(y.mean()-b.mean()):+.2f}; rescued {int((y&~b).sum())} spoiled {int((~y&b).sum())}; steps {np.mean([t for *_, t in rows]):.0f})")
    for H, fr in ((520, 520), (700, 699)):
        Ytr = {k: bool(v[H - 1]) for k, v in TRt.items()}; Str_ = {k: v[fr] for k, v in Str.items() if fr in v}
        ti = sorted({i for (i, k) in Ytr if all((i, j) in Str_ and (i, j) in Ytr for j in range(3))}); thr = pick(Str_, Ytr, ti)
        for split in ("fresh", "heldout"):
            TR = traces_of(pol, split); Yh = {k: bool(v[H - 1]) for k, v in TR.items()}; S = {k: v[fr] for k, v in vl(pol, split).items() if fr in v}
            hi = sorted({i for (i, k) in Yh if all((i, j) in S and (i, j) in Yh for j in range(3))})
            if not hi: continue
            s, a, r, sp, per = run_retry(S, Yh, hi, thr); lo, up = boot(per)
            first = np.mean([Yh[(i, j)] for i in hi for j in range(3)]); orc = np.mean([max(Yh[(i, j)] for j in range(3)) for i in hi])
            print(f"  RETRY @{H} {split} ({len(hi)} inst, train-fit thr {thr:.3f} on {len(ti)} train inst): {100*s:.1f} vs first {100*first:.1f} ({100*(s-first):+.1f}, "
                  f"{100*(s-first)/max(orc-first,1e-9):.0f}% headroom) at {a:.2f} att; rescued {r:.1f} spoiled {sp:.1f} [CI {lo:+.1f},{up:+.1f}]")
