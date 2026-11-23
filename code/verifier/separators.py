"""STOP separators (locked_v3 'separators'; POST-VERDICT diagnostics). Uses deployed locked dense scores (crossfit2/deployed_*).
(a) locked per-task T on held-out attempts 2-3 and pooled with fresh attempt 1 (vs locked verifier STOP)
(b) cross-policy clock: the other policy's per-task T table
(c) matched-steps clock: per-task T refit on training traces maximising success s.t. mean steps <= verifier OOF training mean steps
    (greedy marginal exchange over the 10 tasks on the {50..520} grid); success-vs-steps curve points for both
(d) within-task shuffle: success at own verifier stop time vs another same-(policy, split, attempt, base task) instance's stop time,
    averaged over all assignments; no-fire = 520."""
import json, sys
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from crossfit2 import first_fire, CHECKS, valid_trace
L = json.loads((V / "crossfit2" / "locked_v3.json").read_text())


def stops(pol_src, S, rule):
    out = {}
    for k, v in S.items():
        sc = np.array([v[str(t)] for t in CHECKS]); j = int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0])
        out[tuple(map(int, k.split("_")))] = CHECKS[j] if j < len(CHECKS) else 520
    return out


def episodes_tr(pol, split, trials):
    out = {}
    for e in episodes(pol, split):
        if e["trial"] not in trials: continue
        tr = valid_trace(e) if split == "train" else trace(e)
        if tr is not None: out[(e["task_id"], e["trial"])] = tr
    return out


def main():
    P = print
    for pol in ("fastwam", "pi05"):
        other = "pi05" if pol == "fastwam" else "fastwam"
        ptT = {int(b): T for b, T in L["addendum"]["pertask_fixed_T"][pol].items()}
        ptO = {int(b): T for b, T in L["addendum"]["pertask_fixed_T"][other].items()}
        rule = L[pol]["rule"]
        sets = {"held-out att 2-3": ("heldout", {1, 2}), "fresh att 1": ("fresh", {0})}
        pooled = []
        P(f"\n## [{pol}] separators (post-verdict diagnostics)")
        # (c) matched-steps clock from training
        Ttr = episodes_tr(pol, "train", {0, 1, 2})
        oof = json.loads((V / "crossfit2" / f"oof_{pol}_dense.json").read_text()); st_tr = stops(pol, oof, rule)
        vsteps = np.mean([st_tr[k] for k in Ttr]); grid = list(range(50, 521, 10))
        by = {b: [k for k in Ttr if BASE[k[0]] == b] for b in range(10)}
        succ = {b: {T: np.mean([Ttr[k][T - 1] for k in by[b]]) for T in grid} for b in range(10)}
        w = {b: len(by[b]) / len(Ttr) for b in range(10)}
        T = {b: 520 for b in range(10)}
        def ms(T): return sum(w[b] * T[b] for b in range(10))
        while ms(T) > vsteps:   # greedy: lower the task whose step cut loses least success per step saved
            best = None
            for b in range(10):
                if T[b] <= 50: continue
                cands = [t for t in grid if t < T[b]]
                for t in cands:
                    loss = (succ[b][T[b]] - succ[b][t]) * w[b]; save = (T[b] - t) * w[b]
                    r = loss / save
                    if best is None or r < best[0]: best = (r, b, t)
            T[best[1]] = best[2]
        # then re-raise greedily where budget allows maximising success
        P(f"  (c) verifier OOF training mean steps {vsteps:.0f}; matched-steps clock T = {T} (train mean steps {ms(T):.0f}, "
          f"train success {100*sum(w[b]*succ[b][T[b]] for b in range(10)):.1f} vs verifier OOF {100*np.mean([Ttr[k][st_tr[k]-1] for k in Ttr]):.1f})")
        for nm, (split, trials) in sets.items():
            TR = episodes_tr(pol, split, trials)
            S = json.loads((V / "crossfit2" / f"deployed_{pol}_dense_on_{pol}_{split}.json").read_text())
            st = stops(pol, S, rule); keys = sorted(k for k in TR if k in st)
            y520 = np.array([TR[k][519] for k in keys]); yv = np.array([TR[k][st[k] - 1] for k in keys])
            yt = np.array([TR[k][ptT[BASE[k[0]]] - 1] for k in keys]); yo = np.array([TR[k][ptO[BASE[k[0]]] - 1] for k in keys])
            ym = np.array([TR[k][T[BASE[k[0]]] - 1] for k in keys])
            # (d) shuffle within (attempt index, base task)
            sh = []
            for k in keys:
                grp = [k2 for k2 in keys if k2[1] == k[1] and BASE[k2[0]] == BASE[k[0]] and k2 != k]
                sh.append(np.mean([TR[k][st[k2] - 1] for k2 in grp]) if grp else TR[k][st[k] - 1])
            sh = np.array(sh)
            pooled.append((keys, y520, yv, yt, yo, ym, sh, [st[k] for k in keys], [ptT[BASE[k[0]]] for k in keys], [T[BASE[k[0]]] for k in keys]))
            f = lambda a: f"{100*a.mean():.1f} ({100*(a.mean()-y520.mean()):+.1f})"
            P(f"  [{nm}] n={len(keys)}: 520 {100*y520.mean():.1f} | verifier {f(yv)} steps {np.mean([st[k] for k in keys]):.0f} | (a) per-task T {f(yt)} steps {np.mean([ptT[BASE[k[0]]] for k in keys]):.0f} "
              f"| (b) cross-policy clock ({other}'s table) {f(yo)} | (c) matched-steps clock {f(ym)} steps {np.mean([T[BASE[k[0]]] for k in keys]):.0f} | (d) shuffled verifier times {f(sh)} (own − shuffled {100*(yv.mean()-sh.mean()):+.1f})")
        cat = lambda i: np.concatenate([p[i] for p in pooled])
        y520, yv, yt, yo, ym, sh = (cat(i) for i in range(1, 7))
        P(f"  [POOLED held-out 2-3 + fresh 1] n={len(y520)}: verifier − per-task T {100*(yv.mean()-yt.mean()):+.2f}; verifier − cross clock {100*(yv.mean()-yo.mean()):+.2f}; "
          f"verifier − matched-steps clock {100*(yv.mean()-ym.mean()):+.2f}; own − shuffled {100*(yv.mean()-sh.mean()):+.2f}; steps verifier {np.mean(cat(7)):.0f} / per-task {np.mean(cat(8)):.0f} / matched {np.mean(cat(9)):.0f}")
        # success-vs-steps curves on training traces: verifier (vary thr) vs clock (uniform scaling of per-task T)
        curve = []
        for thr in np.arange(0, 12.1, 1.0):
            r = dict(rule, thr=thr); s_ = stops(pol, oof, r)
            curve.append(f"v(thr {thr:.0f}): {np.mean([s_[k] for k in Ttr]):.0f} steps {100*np.mean([Ttr[k][s_[k]-1] for k in Ttr]):.1f}")
        for a in (0.6, 0.7, 0.8, 0.9, 1.0):
            Tb = {b: max(50, int(round(a * ptT[b] / 10)) * 10) for b in range(10)}
            curve.append(f"clock x{a}: {np.mean([Tb[BASE[k[0]]] for k in Ttr]):.0f} steps {100*np.mean([Ttr[k][Tb[BASE[k[0]]]-1] for k in Ttr]):.1f}")
        P("  training success-vs-steps curve points: " + " | ".join(curve))


if __name__ == "__main__":
    main()
