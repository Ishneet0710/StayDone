"""Fresh-set RETRY and COMBINED with the LOCKED rules (locked_v2.json), 3 attempts per fresh instance, both policies (+cross).
Horizon 520 for every decision number (addendum): RETRY scores the frame at 520 and the attempt outcome is the flag after step 520;
COMBINED = locked STOP within each attempt, reset if no fire by 520, <=3 attempts. Order-averaged over the 6 attempt orders;
baseline = order-averaged first attempt at 520; oracle = any-of-3 at 520. Secondary: RETRY on frame 699 / flag at 700.
usage: CUDA_VISIBLE_DEVICES=g python fresh_retry.py"""
import json, sys, itertools
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from crossfit2 import load, logits, first_fire, CHECKS, T0
from apply2 import fold_models, boot
LOCK = json.loads((V / "crossfit2" / "locked_v2.json").read_text()); ORD = list(itertools.permutations(range(3)))


def main():
    L = []; P = lambda s: (print(s, flush=True), L.append(s))
    data = {p: load(p, "fresh") for p in ("fastwam", "pi05")}
    for tgt in ("fastwam", "pi05"):
        D = data[tgt]; byi = {}
        for d in D:
            if d["tr"] is not None: byi.setdefault(d["key"][0], {})[d["key"][1]] = d
        inst = sorted(i for i, v in byi.items() if all(j in v for j in range(3)))
        ptT = {int(b): T for b, T in LOCK["addendum"]["pertask_fixed_T"][tgt].items()}
        for H, fr in ((520, 520), (700, 699)):
            first = np.mean([byi[i][j]["tr"][H - 1] for i in inst for j in range(3)]); orc = np.mean([max(byi[i][j]["tr"][H - 1] for j in range(3)) for i in inst])
            P(f"\n[{tgt}] fresh, {len(inst)} instances x 3 attempts, horizon {H}{' (PRIMARY per addendum)' if H == 520 else ' (secondary)'}: "
              f"order-averaged first attempt {100*first:.1f}, oracle any-of-3 {100*orc:.1f}")
            if H == 520:
                pt = np.mean([byi[i][j]["tr"][ptT[BASE[i]] - 1] for i in inst for j in range(3)])
                P(f"  per-task fixed T single attempt (locked): {100*pt:.1f} ({100*(pt-first):+.1f})")
            for src in ("fastwam", "pi05"):
                c = LOCK[src]["candidate"]; S = logits(fold_models(src, c), D, c); thr = LOCK[src]["retry_thr"]; rule = LOCK[src]["rule"]
                from grid import logit_table
                S520, _ = logit_table(src, tgt, "fresh")
                for k in S:
                    if k in S520: S[k][520] = S520[k][520]
                res, att, per = [], [], {}
                for o in ORD:
                    for i in inst:
                        for a, j in enumerate(o):
                            if S[(i, j)][fr] > thr or a == 2: y = byi[i][j]["tr"][H - 1]; break
                        res.append(y); att.append(a + 1); per[i] = per.get(i, 0) + (float(y) - float(byi[i][o[0]]["tr"][H - 1])) / 6
                v = np.array([per[i] for i in inst]); rng = np.random.default_rng(0)
                bs = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(2000)]
                P(f"  RETRY head {src}/{c} (locked thr {thr}){'' if src == tgt else ' [CROSS]'}: {100*np.mean(res):.1f} at {np.mean(att):.2f} att "
                  f"({100*(np.mean(res)-first):+.1f}, {100*(np.mean(res)-first)/max(orc-first,1e-9):.0f}% of headroom) [CI {100*np.percentile(bs,2.5):+.1f},{100*np.percentile(bs,97.5):+.1f}]")
                if H == 520:
                    cr, cs, ca = [], [], []
                    for o in ORD:
                        for i in inst:
                            steps = 0
                            for a, j in enumerate(o):
                                d = byi[i][j]; sc = np.array([S[(i, j)][t] for t in CHECKS])
                                jj = int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0])
                                if jj < len(CHECKS): t = CHECKS[jj]; steps += t; out = d["tr"][t - 1]; break
                                steps += T0
                                if a == 2: out = d["tr"][T0 - 1]; break
                            cr.append(out); cs.append(steps); ca.append(a + 1)
                    P(f"  COMBINED head {src}/{c} (locked STOP k={rule['k']} thr={rule['thr']}){'' if src == tgt else ' [CROSS]'}: {100*np.mean(cr):.1f} "
                      f"({100*(np.mean(cr)-first):+.1f}) at {np.mean(ca):.2f} attempts, {np.mean(cs):.0f} total steps")
    (V / "crossfit2" / "fresh_retry.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main()
