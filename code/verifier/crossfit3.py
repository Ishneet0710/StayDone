"""Representation ablations on cached DINOv2 features (lead item b): identical DENSE labels (every stored check labelled by the
per-step flag), identical 5 instance folds, identical rule search as crossfit2 (C=10, k 1..4, logit grid, smoothed OOF Delta),
deployed = mean of 5 fold heads. Only the input changes:
  last1    : current frame only (= the locked head type)
  lastK    : mean of the last K stored frames at 10-step spacing (K = 2, 4, 8, 16)
  cat      : current frame tokens ++ prefix-mean tokens (68 tokens)
  prefix   : prefix mean only (16 uniformly sampled stored frames in [0, t])
Report: OOF Delta, STOP on held-out attempts 2-3 (locked-style own rule), RETRY (train-tuned on OOF triples, order-averaged on
held-out triples).  usage: CUDA_VISIBLE_DEVICES=g python crossfit3.py"""
import json, sys, itertools
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from train_head import Head
import crossfit2 as CF
from crossfit2 import CHECKS, T0, select, items_of, stop_apply, first_fire
from retry_matched import run_retry
torch.set_num_threads(4)
FOLDS = CF.FOLDS
VARIANTS = ["last1", "last2", "last4", "last8", "last16", "cat", "prefix"]
GRIDF = list(range(0, 700, 10)) + [699]


def feat(d, t, v):
    pos, Fm = d["pos"], d["F"]
    cur = Fm[pos[t]].astype(np.float32)
    if v == "last1": return cur
    if v.startswith("last"):
        K = int(v[4:]); base = t if t % 10 == 0 else t
        fr = [t] + [j for j in range((t // 10) * 10 - (0 if t % 10 else 10), -1, -10)][:K - 1]
        fr = [j for j in fr if j in pos][:K]
        return Fm[[pos[j] for j in fr]].astype(np.float32).mean(0)
    pre = CF.prefix_feat(d, t).astype(np.float32)
    return pre if v == "prefix" else np.concatenate([cur, pre], 0)


def build(D, v):
    for d in D:
        if d["tr"] is not None:
            fr = [t for t in GRIDF if t in d["pos"]]
            d["X_" + v] = np.stack([feat(d, t, v) for t in fr]).astype(np.float16)
            d["Y_" + v] = np.array([0.0 if t == 0 else float(d["tr"][t - 1]) for t in fr], np.float32)
        d["S_" + v] = np.stack([feat(d, int(t), v) for t in d["sf"]]).astype(np.float16)


def train(D, v, epochs=30):
    torch.manual_seed(0)
    X = torch.tensor(np.concatenate([d["X_" + v] for d in D if "X_" + v in d])); Y = torch.tensor(np.concatenate([d["Y_" + v] for d in D if "Y_" + v in d]))
    B = torch.tensor(np.concatenate([np.full(len(d["Y_" + v]), d["e"]["base"]) for d in D if "Y_" + v in d]))
    m = Head(ntok=X.shape[1]).cuda(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    n = len(Y); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * ((n + 255) // 256))
    for ep in range(epochs):
        perm = torch.randperm(n); m.train()
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = F.binary_cross_entropy_with_logits(m(X[idx].cuda(), B[idx].cuda()), Y[idx].cuda())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m.eval()


@torch.no_grad()
def score(ms, D, v):
    out = {}
    for d in D:
        x = torch.tensor(d["S_" + v]).cuda(); b = torch.full((len(d["sf"]),), d["e"]["base"]).cuda()
        lg = torch.stack([m(x, b) for m in ms]).mean(0).cpu().numpy(); out[d["key"]] = {int(t): float(s) for t, s in zip(d["sf"], lg)}
    return out


def retry_rows(S, D):
    Y = {d["key"]: bool(d["tr"][-1]) for d in D if d["tr"] is not None}; S7 = {k: v[699] for k, v in S.items() if 699 in v}
    inst = sorted({i for (i, k) in Y if all((i, j) in Y and (i, j) in S7 for j in range(3))})
    return S7, Y, inst


def main():
    L = []; P = lambda s: (print(s, flush=True), L.append(s))
    for pol in ("fastwam", "pi05"):
        Dt = CF.load(pol, "train"); Dh = CF.load(pol, "heldout")
        P(f"\n## [{pol}]")
        for v in VARIANTS:
            build(Dt, v); build(Dh, v)
            oof, ms = {}, []
            for f in range(5):
                tr_ = [d for d in Dt if FOLDS[str(d["key"][0])] != f]; te = [d for d in Dt if FOLDS[str(d["key"][0])] == f]
                m = train(tr_, v); ms.append(m); oof.update(score([m], te, v))
            rule, _ = select(oof, items_of(Dt, oof))
            Sh = score(ms, Dh, v)
            r = stop_apply(Sh, Dh, rule, trials={1, 2})
            S7o, Yo, io = retry_rows(oof, Dt); S7h, Yh, ih = retry_rows(Sh, Dh)
            best = None
            for thr in np.concatenate([[np.inf], CF.GRID[::-1]]):
                s, a, *_ = run_retry(S7o, Yo, io, thr); c = (round(s, 12), -a)
                if best is None or c > best: best, bt = c, thr
            s, a, rs, sp, _ = run_retry(S7h, Yh, ih, bt); first = np.mean([Yh[(i, j)] for i in ih for j in range(3)])
            P(f"  {v:7s} OOF Delta {100*rule['raw_delta']:+.2f} (k={rule['k']}, thr={rule['thr']}) | STOP held-out att 2-3 n={r['n']}: {100*r['succ']:.1f} vs 520 {100*r['base']:.1f} "
              f"({100*(r['succ']-r['base']):+.1f}; {r['resc']}/{r['spoil']}; steps {r['steps']:.0f}) | RETRY (thr {bt}) {100*s:.1f} vs first {100*first:.1f} ({100*(s-first):+.1f}) at {a:.2f} att; {rs:.1f}/{sp:.1f}")
            for d in Dt + Dh:
                for k in ("X_" + v, "Y_" + v, "S_" + v): d.pop(k, None)
    (V / "crossfit2" / "repr_ablation.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main()
