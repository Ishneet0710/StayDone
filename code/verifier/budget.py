"""Label-budget curve (R7/lead item 4). Nested, base-task-stratified 25% / 50% / 100% subsets of the 353 training instances
(25 subset of 50 subset of 100). Per subset: the dense (locked-type) head is cross-fitted (5 folds restricted to the subset), RETRY threshold
selected on the subset's OOF training triples only; deployed = mean of the subset's 5 fold heads on held-out. TOPReward /
Robometer thresholds are fit on the SAME subset's triples. Two operating points: (a) label-tuned (max order-averaged retry success,
ties fewer attempts), (b) cost-matched: threshold whose subset mean attempts is closest to 1.6. y = held-out RETRY gain as % of
any-of-3 oracle headroom, common instance set, order-averaged.  Supervision counted: labelled training rollouts = 3 x instances."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
import crossfit2 as CF
from retry_matched import run_retry, triples, ext
FOLDS = CF.FOLDS


def subsets():
    rng = np.random.default_rng(20261125); order = {}
    for b in range(10):
        ids = sorted(r["task_id"] for r in SPLIT["train"] if r["base"] == b); rng.shuffle(ids)
        for j, t in enumerate(ids): order[t] = (j + 0.5) / len(ids)
    return {fr: {t for t, q in order.items() if q <= fr} for fr in (0.25, 0.5, 1.0)}


def pick(S, Y, inst, mode):
    vals = np.unique(np.quantile([S[(i, j)] for i in inst for j in range(3)], np.linspace(0, 1, 201)))
    best = None
    for thr in np.concatenate([[np.inf], vals[::-1]]):
        s, a, *_ = run_retry(S, Y, inst, thr)
        c = (round(s, 12), -a) if mode == "tuned" else (-abs(a - 1.6), s)
        if best is None or c > best: best, bt = c, thr
    return bt


def main():
    L = []; P = lambda s: (print(s, flush=True), L.append(s))
    SUB = subsets()
    for pol in ("fastwam", "pi05"):
        Dtr = CF.load(pol, "train", need_train=True); Dh = CF.load(pol, "heldout")
        Ytr, Yh = triples(pol, "train"), triples(pol, "heldout")
        zs = {"TOPReward-32B yn": (ext(pol, "train", "topreward_32b", "yn"), ext(pol, "heldout", "topreward_32b", "yn")),
              "Robometer-4B succ": (ext(pol, "train", "robometer_4b", "succ_last"), ext(pol, "heldout", "robometer_4b", "succ_last"))}
        full = lambda d, Y: {i for (i, k) in Y if all((i, j) in d for j in range(3))}
        hinst = full(Yh, Yh)
        zs = {k: v for k, v in zs.items() if len(full(v[1], Yh)) >= 0.7 * len(hinst)}
        common = sorted(hinst.intersection(*[full(he, Yh) for _, he in zs.values()]))
        first = np.mean([Yh[(i, j)] for i in common for j in range(3)]); orc = np.mean([max(Yh[(i, j)] for j in range(3)) for i in common])
        P(f"\n## [{pol}] label budget, held-out common instances {len(common)}: first {100*first:.1f}, oracle {100*orc:.1f}")
        for fr, sub in SUB.items():
            Ds = [d for d in Dtr if d["key"][0] in sub]; oof, models = {}, []
            for f in range(5):
                tr_ = [d for d in Ds if FOLDS[str(d["key"][0])] != f]; te = [d for d in Ds if FOLDS[str(d["key"][0])] == f]
                m, _, _ = CF.train(tr_, "dense"); models.append(m); oof.update(CF.logits([m], te))
            dep = CF.logits(models, Dh)
            Sh = {k: v[699] for k, v in dep.items() if 699 in v}; So = {k: v[699] for k, v in oof.items() if 699 in v}
            rows = {"verifier dense (locked head type)": (So, Sh)}
            rows.update({k: ({kk: vv for kk, vv in tr.items() if kk[0] in sub}, he) for k, (tr, he) in zs.items()})
            for nm, (Str, She) in rows.items():
                tinst = sorted(full(Str, {k: v for k, v in Ytr.items() if k[0] in sub}))
                cells = []
                for mode in ("tuned", "cost1.6"):
                    thr = pick(Str, Ytr, tinst, mode); s, a, *_ = run_retry(She, Yh, common, thr)
                    cells.append(f"{mode}: {100*s:.1f} ({a:.2f} att, {100*(s-first):+.1f}, {100*(s-first)/(orc-first):.0f}% headroom)")
                P(f"  {int(fr*100):3d}% ({len(sub)} inst = {3*len(sub)} labelled rollouts) {nm:20s} " + " | ".join(cells))
    (V / "crossfit2" / "budget.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main()
