"""5-fold cross-fitted STOP/RETRY rule selection (lead's protocol, 22 Nov).
Folds = 5 groups of TRAINING instances (stratified by base task).  For each fold f: train the head (main labels, same recipe
as train_head.py) on the other 4/5 of instances (old fixed-horizon rollouts + their logged labels), score fold f's episodes.
Out-of-fold (OOF) scores over all training episodes + their per-step traces (open-loop action replay, kept only if it reproduces
the logged first_success_step and success_at_end) -> pick (C in {10,50}, k in {1,2,3}, thr) by replaying the exact stop rule;
ties -> smaller k, then C=10, then higher thr.  RETRY thr likewise on OOF final-frame scores of the training triples.
Then the final head is trained on ALL training instances and the locked rules are applied ONCE to held-out
(attempt 1 for STOP, triples for RETRY), both policies + cross-policy.  Held-out is never used for a choice.
usage: CUDA_VISIBLE_DEVICES=g python crossfit.py"""
import json, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from train_head import Head, samples
from stop_eval import evaluate, retry, oracle_grid, T0
torch.set_num_threads(4)
CHK = sorted(set(range(10, T0, 10)) | {699})
OUT = V / "crossfit"; OUT.mkdir(exist_ok=True)


def make_folds():
    f = OUT / "folds.json"
    if f.exists(): return json.loads(f.read_text())
    rng = np.random.default_rng(20261123); folds = {}
    for b in range(10):
        ids = sorted(r["task_id"] for r in SPLIT["train"] if r["base"] == b); rng.shuffle(ids)
        for j, t in enumerate(ids): folds[str(t)] = (j + b) % 5
    f.write_text(json.dumps(folds)); return folds


def load_policy(pol, split):
    """per episode: train samples (X,Y) and check-frame features (for scoring)"""
    D = []
    for e in episodes(pol, split):
        z = np.load(V / "feats" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz"); pos = {int(i): k for k, i in enumerate(z["idx"])}; f = z["feat"]
        d = dict(e=e, key=(e["task_id"], e["trial"]), cf=np.asarray([c for c in CHK if c in pos]))
        d["cX"] = f[[pos[c] for c in d["cf"]]]
        if split == "train":
            rng = np.random.default_rng([e["task_id"], e["trial"]])
            sm = [(j, y) for j, y in samples(e, "main", rng) if j in pos]
            d["X"] = f[[pos[j] for j, _ in sm]]; d["Y"] = np.array([y for _, y in sm], np.float32)
        D.append(d)
    return D


def train(D, epochs=30, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(np.concatenate([d["X"] for d in D])); Y = torch.tensor(np.concatenate([d["Y"] for d in D]))
    B = torch.tensor(np.concatenate([[d["e"]["base"]] * len(d["Y"]) for d in D]))
    m = Head().cuda(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    n = len(Y); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * ((n + 255) // 256))
    for ep in range(epochs):
        perm = torch.randperm(n); m.train()
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = F.binary_cross_entropy_with_logits(m(X[idx].cuda(), B[idx].cuda()), Y[idx].cuda())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m.eval(), n, int(Y.sum())


@torch.no_grad()
def score(m, D):
    out = {}
    for d in D:
        p = torch.sigmoid(m(torch.tensor(d["cX"]).cuda(), torch.full((len(d["cf"]),), d["e"]["base"]).cuda())).cpu().numpy()
        out[d["key"]] = {int(c): float(v) for c, v in zip(d["cf"], p)}
    return out


def train_traces(pol):
    TR = {}
    for e in episodes(pol, "train"):
        tr = trace(e)
        if tr is None: continue
        s = int(tr.argmax()) + 1 if tr.any() else -1
        if s == e["first_success_step"] and bool(tr[-1]) == e["success_at_end"]: TR[(e["task_id"], e["trial"])] = tr
    return TR


def pick_stop(S, TR):
    ids = sorted(i for i in TR if i in S)
    vals = np.array([v for i in ids for t, v in S[i].items() if t < T0])
    cands = np.unique(np.concatenate([[np.inf], np.quantile(vals, np.linspace(0, 1, 1001)), np.sort(vals)[-300:]]))[::-1]
    res = []
    for k in (1, 2, 3):
        for C in (10, 50):
            ts = list(range(C, T0, C)); tot = np.zeros(len(cands))
            for i in ids:
                sc = np.array([S[i][t] for t in ts]); y = np.array([TR[i][t - 1] for t in ts] + [TR[i][T0 - 1]], float)
                mw = np.array([sc[max(0, j - k + 1):j + 1].min() if j >= k - 1 else -np.inf for j in range(len(ts))])
                fire = mw[None, :] > cands[:, None]
                first = np.where(fire.any(1), fire.argmax(1), len(ts))
                tot += y[first]
            for thr, v in zip(cands, tot / len(ids)):
                res.append((v, -k, -C, thr))
    best = max(res)
    succ, k, C, thr = best[0], -best[1], -best[2], best[3]
    chk = evaluate(S, TR, ids, thr, C, k)["succ"]; assert abs(chk - succ) < 1e-9, (chk, succ)
    table = {f"C{C_}k{k_}": max(r[0] for r in res if r[1] == -k_ and r[2] == -C_) for k_ in (1, 2, 3) for C_ in (10, 50)}
    return dict(C=int(C), k=int(k), thr=float(thr), oof_succ=float(succ), oof_base=float(np.mean([TR[i][T0 - 1] for i in ids])),
                oof_oracle=float(oracle_grid(TR, ids, C)), n=len(ids), best_per_rule=table)


def pick_retry(S, TR):
    inst = sorted({t for (t, k) in TR if all((t, j) in TR and (t, j) in S for j in range(3))})
    best, bthr = (-1, 9), np.inf
    for thr in np.concatenate([[np.inf], np.unique([S[(t, j)][699] for t in inst for j in range(3)])[::-1]]):
        s, a = retry(S, TR, inst, thr)
        if (s, -a) > best: best, bthr = (s, -a), thr
    first = np.mean([TR[(t, 0)][-1] for t in inst]); orc = np.mean([max(TR[(t, j)][-1] for j in range(3)) for t in inst])
    return dict(thr=float(bthr), oof_succ=float(best[0]), oof_att=float(-best[1]), n_inst=len(inst), first=float(first), oracle=float(orc))


def main():
    folds = make_folds(); L = []
    P = lambda s: (print(s, flush=True), L.append(s))
    data = {p: load_policy(p, "train") for p in ("fastwam", "pi05")}
    held = {p: load_policy(p, "heldout") for p in ("fastwam", "pi05")}
    rules, final_scores = {}, {}
    for pol in ("fastwam", "pi05"):
        D = data[pol]; oof = {}
        for f in range(5):
            tr_ = [d for d in D if folds[str(d["key"][0])] != f]; te = [d for d in D if folds[str(d["key"][0])] == f]
            m, n, npos = train(tr_); oof.update(score(m, te))
            P(f"[{pol}] fold {f}: train samples {n} (pos {npos}), scored {len(te)} OOF episodes")
        json.dump({f"{k[0]}_{k[1]}": v for k, v in oof.items()}, open(OUT / f"oof_{pol}.json", "w"))
        TR = train_traces(pol)
        st = pick_stop(oof, TR); rt = pick_retry(oof, TR); rules[pol] = dict(stop=st, retry=rt)
        P(f"[{pol}] OOF traced episodes {st['n']}: fixed520 {st['oof_base']:.3f}, oracle grid C={st['C']} {st['oof_oracle']:.3f}; "
          f"LOCKED STOP rule C={st['C']} k={st['k']} thr={st['thr']:.5g} -> OOF {st['oof_succ']:.3f} ({100*(st['oof_succ']-st['oof_base']):+.1f})")
        P(f"[{pol}] OOF best per rule: " + ", ".join(f"{k} {v:.3f}" for k, v in st["best_per_rule"].items()))
        P(f"[{pol}] LOCKED RETRY thr={rt['thr']:.5g} -> OOF {rt['oof_succ']:.3f} at {rt['oof_att']:.2f} att (first {rt['first']:.3f}, oracle {rt['oracle']:.3f}, {rt['n_inst']} inst)")
        if "--dry" in sys.argv: continue
        m, n, npos = train(D); torch.save(dict(state=m.state_dict(), policy=pol, labels="main_all"), V / "models" / f"{pol}_main_all.pt")
        final_scores[pol] = {tgt: score(m, held[tgt]) for tgt in ("fastwam", "pi05")}
        P(f"[{pol}] final head trained on all {len(set(d['key'][0] for d in D))} training instances ({n} samples)")
    if "--dry" in sys.argv:
        print("dry run: stop before held-out"); return
    json.dump(rules, open(OUT / "locked_rules.json", "w"), indent=1)
    # ---- apply once to held-out ----
    P("\n## Held-out (locked rules applied once)")
    for src in ("fastwam", "pi05"):
        st, rt = rules[src]["stop"], rules[src]["retry"]
        for tgt in ("fastwam", "pi05"):
            S = final_scores[src][tgt]; TRh = {}
            for e in episodes(tgt, "heldout"): TRh[(e["task_id"], e["trial"])] = trace(e)
            ids = sorted(i for i in TRh if i[1] == 0)
            r = evaluate(S, TRh, ids, st["thr"], st["C"], st["k"])
            P(f"STOP head {src} (C={st['C']} k={st['k']} thr={st['thr']:.5g}) -> {tgt} att1 n={r['n']}: {r['succ']:.3f} vs fixed520 {r['base']:.3f} "
              f"({100*(r['succ']-r['base']):+.1f} pts) rescues {r['resc']} spoiled {r['spoil']} mean steps {r['steps']:.0f} stopped-early {r['early']:.2f}"
              f"{'' if src == tgt else ' [CROSS-POLICY]'}")
            inst = sorted({t for (t, k) in TRh if all((t, j) in TRh for j in range(3))})
            first = np.mean([TRh[(t, 0)][-1] for t in inst]); orc = np.mean([max(TRh[(t, j)][-1] for j in range(3)) for t in inst])
            s, a = retry(S, TRh, inst, rt["thr"])
            P(f"RETRY head {src} (thr={rt['thr']:.5g}) -> {tgt} {len(inst)} inst: {s:.3f} at {a:.2f} att vs first {first:.3f} ({100*(s-first):+.1f}), oracle {orc:.3f}"
              f"{'' if src == tgt else ' [CROSS-POLICY]'}")
            json.dump({f"{k[0]}_{k[1]}": v for k, v in S.items()}, open(OUT / f"final_{src}_on_{tgt}.json", "w"))
    (OUT / "crossfit_log.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main()
