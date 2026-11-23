"""ONE matched RETRY decision table (R8 a): common instance set per policy (every included scorer has all 3 held-out attempts),
every scorer gets the SAME training-side threshold selection (maximise order-averaged retry success on the training triples,
ties -> fewer attempts) plus label-free q30/q50 rows; blind accept/reset at matched mean attempts (analytic); order-averaged
retry over the 6 attempt orders with the order-averaged first-attempt baseline; rescued/spoiled (avg over orders);
instance-clustered paired bootstrap (appendix).  Rule: accept attempt if final-frame score > thr else reset; 3rd forced;
outcome = flag at the end of the accepted attempt (tr[-1])."""
import json, sys, itertools
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from crossfit2 import valid_trace
ORD = list(itertools.permutations(range(3)))


def triples(pol, split):
    out = {}
    for e in episodes(pol, split):
        tr = valid_trace(e) if split == "train" else trace(e)
        if tr is not None: out[(e["task_id"], e["trial"])] = bool(tr[-1])
    return out


def ext(pol, split, model, key):
    run = RUNS[(pol, split)]; d = {}
    for e in episodes(pol, split):
        f = R / run / f"reward_scores/trial{e['trial']}/{model}/jobs/full_{e['task_id']}.json"
        if f.exists(): d[(e["task_id"], e["trial"])] = json.loads(f.read_text())["comps"][key]
    return d


def head(pol, split, src, cand):
    f = V / "crossfit2" / (f"oof_{pol}_{cand}.json" if split == "train" else f"deployed_{src}_{cand}_on_{pol}_heldout.json")
    if not f.exists(): return {}
    return {tuple(map(int, k.split("_"))): v["699"] for k, v in json.loads(f.read_text()).items() if "699" in v}


def vlm(pol, split, key="yn_any"):
    d = {}
    for f in (V / "vlm" / "yn32" / RUNS[(pol, split)]).glob("*.json"):
        t, k = map(int, f.stem.replace("task", "").split("_trial")); v = json.loads(f.read_text())
        if "699" in v: d[(t, k)] = v["699"][key]
    return d


def run_retry(S, Y, inst, thr):
    """order-averaged: success, attempts, rescued, spoiled (per-order averages), per-instance delta for bootstrap"""
    succ, att, resc, spoil, per = [], [], 0, 0, {}
    for o in ORD:
        for i in inst:
            for a, j in enumerate(o):
                if S[(i, j)] > thr or a == 2: y = Y[(i, j)]; break
            f = Y[(i, o[0])]; succ.append(y); att.append(a + 1); resc += (y and not f); spoil += (f and not y)
            per[i] = per.get(i, 0) + (float(y) - float(f)) / len(ORD)
    return np.mean(succ), np.mean(att), resc / len(ORD), spoil / len(ORD), per


def pick(S, Y, inst):
    vals = np.unique(np.quantile([S[(i, j)] for i in inst for j in range(3)], np.linspace(0, 1, 401)))
    best = None
    for thr in np.concatenate([[np.inf], vals[::-1]]):
        s, a, *_ = run_retry(S, Y, inst, thr); c = (round(s, 12), -a)
        if best is None or c > best: best, bt = c, thr
    return bt


def blind(Y, inst, A):
    """accept each attempt with prob p (3rd forced) such that E[attempts] = A; exact order-averaged expectation"""
    from scipy.optimize import brentq
    p = brentq(lambda p: 1 + (1 - p) + (1 - p) ** 2 - A, 1e-9, 1) if A < 3 else 0.0
    s = np.mean([p * Y[(i, o[0])] + (1 - p) * p * Y[(i, o[1])] + (1 - p) ** 2 * Y[(i, o[2])] for o in ORD for i in inst])
    return s, p


def boot(per, reps=2000):
    inst = list(per); v = np.array([per[i] for i in inst]); rng = np.random.default_rng(0)
    b = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(reps)]
    return 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)


def main():
    L = []; P = lambda s: (print(s, flush=True), L.append(s))
    for pol in ("fastwam", "pi05"):
        Ytr, Yh = triples(pol, "train"), triples(pol, "heldout")
        other = "pi05" if pol == "fastwam" else "fastwam"
        sc = {}
        for nm, args in (("TOPReward-32B s_top", ("topreward_32b", "s_top")), ("TOPReward-32B yn", ("topreward_32b", "yn")),
                         ("Robometer-4B succ", ("robometer_4b", "succ_last")), ("Robometer-4B prog", ("robometer_4b", "prog_last")),
                         ("VLM-8B yes/no margin", ("yesno_8b", "yn_logit")), ("RoboReward-4B exp score", ("roboreward_4b", "exp_score"))):
            sc[nm] = (ext(pol, "train", *args), ext(pol, "heldout", *args))
        sc["last-image VLM-32B"] = (vlm(pol, "train"), vlm(pol, "heldout"))
        for cand in ("dense", "main", "endpoint", "trunc", "prefix"):
            sc[f"verifier {cand} (own)"] = (head(pol, "train", pol, cand), head(pol, "heldout", pol, cand))
        sc[f"verifier main (cross, from {other})"] = (head(other, "train", other, "main"), head(pol, "heldout", other, "main"))
        full = lambda d, Y: {i for (i, k) in Y if all((i, j) in d for j in range(3))}
        inc, missing = {}, []
        hinst = {i for (i, k) in Yh if all((i, j) in Yh for j in range(3))}
        for nm, (tr, he) in sc.items():
            if len(full(he, Yh)) >= 0.7 * len(hinst) and len(full(tr, Ytr)) >= 0.5 * 353: inc[nm] = (tr, he)
            else: missing.append(f"{nm} (held-out {len(full(he, Yh))}, train {len(full(tr, Ytr))})")
        common = sorted(hinst.intersection(*[full(he, Yh) for _, he in inc.values()]))
        first = np.mean([Yh[(i, j)] for i in common for j in range(3)]); orc = np.mean([max(Yh[(i, j)] for j in range(3)) for i in common])
        P(f"\n## [{pol}] matched RETRY, common held-out instances {len(common)} (order-averaged first attempt {100*first:.1f}, oracle any-of-3 {100*orc:.1f}, headroom {100*(orc-first):.1f})")
        P(f"  not included (insufficient coverage): {'; '.join(missing) if missing else 'none'}")
        ref_att = None
        for nm, (tr, he) in inc.items():
            tinst = sorted(full(tr, Ytr))
            thr = pick(tr, Ytr, tinst)
            s, a, r, sp, per = run_retry(he, Yh, common, thr); lo, hi = boot(per)
            allv = [he[(i, j)] for i in common for j in range(3)]
            q = {qq: run_retry(he, Yh, common, np.quantile(allv, qq))[:4] for qq in (.3, .5)}
            P(f"  {nm:34s} train-tuned ({len(tinst)} train inst): {100*s:.1f} ({a:.2f} att, {100*(s-first):+.1f}, {100*(s-first)/(orc-first):.0f}% headroom; rescued {r:.1f} spoiled {sp:.1f}) [CI {lo:+.1f},{hi:+.1f}]"
              f" | q30 {100*q[.3][0]:.1f} ({q[.3][1]:.2f}) | q50 {100*q[.5][0]:.1f} ({q[.5][1]:.2f})")
            if nm == "verifier main (own)": ref_att = a
        for A in sorted({1.5, 1.6, 1.9} | ({round(ref_att, 2)} if ref_att else set())):
            s, p = blind(Yh, common, A)
            P(f"  blind accept/reset at {A:.2f} attempts (p_accept {p:.2f}): {100*s:.1f} ({100*(s-first):+.1f})")
    (V / "crossfit2" / "retry_matched.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main()
