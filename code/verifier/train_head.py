"""Current-state verifier head on frozen DINOv2 tokens: P(instruction satisfied in this observation now).
Labels (training half only; val instances = verifier/split_val.json held out of training):
  main      : pos = exact first-success frame s, final frame (699) if success_at_end;
              neg = grid frames strictly before s, all grid frames of never-successful episodes,
                    final frame of success_once & not success_at_end (hard negative); post-success non-final = omitted.
  endpoint  : final frame only, label success_at_end.
  truncated : what a success-terminated video offers: pre-success frames neg + s pos; never-successful frames neg;
              no post-success / undone frames.
Cap: <= 8 negatives per episode (2 latest pre-success grid frames + 6 random) .
usage: CUDA_VISIBLE_DEVICES=g python train_head.py --policy fastwam --labels main [--unfreeze 0]
out: verifier/models/<policy>_<labels>.pt + val go/no-go printout."""
import argparse, json, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
torch.set_num_threads(4)


def load_feats(e):
    z = np.load(V / "feats" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz")
    return {int(i): k for k, i in enumerate(z["idx"])}, z["feat"]


def samples(e, labels, rng, cap=8):
    """list of (frame_idx, label)"""
    s, end, once = e["first_success_step"], e["success_at_end"], e["success_once"]
    grid = list(range(0, 700, 10))
    out = []
    if labels == "endpoint":
        return [(699, int(end))]
    if once:
        pre = [j for j in grid if j < s]
        hard = pre[-2:]; rest = [j for j in pre[:-2]]
        neg = hard + (rng.choice(rest, min(len(rest), cap - len(hard)), replace=False).tolist() if rest else [])
        out += [(j, 0) for j in neg]
        if s <= 699: out.append((s, 1))
        if labels == "main":
            out.append((699, int(end)))       # final frame: positive if success_at_end, hard negative if undone
    else:
        out.append((699, 0))
        out += [(j, 0) for j in rng.choice(grid, cap - 1, replace=False).tolist()]
    return out


class Head(nn.Module):
    def __init__(self, d=256, ntask=10, ntok=34):
        super().__init__()
        self.ln = nn.LayerNorm(768); self.proj = nn.Linear(768, d); self.pos = nn.Parameter(torch.zeros(ntok, d))
        self.task = nn.Embedding(ntask, d); self.attn = nn.MultiheadAttention(d, 4, batch_first=True, dropout=0.1)
        self.mlp = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1))
        self.tbias = nn.Embedding(ntask, 1); nn.init.zeros_(self.tbias.weight)

    def forward(self, x, b):                       # x [B,34,768], b [B]
        h = self.proj(self.ln(x.float())) + self.pos
        q = self.task(b)[:, None]
        p, _ = self.attn(q, h, h)
        return self.mlp(torch.cat([p[:, 0], q[:, 0]], -1))[:, 0] + self.tbias(b)[:, 0]


def build(policy, labels, val, rng):
    X, Y, B, meta = [], [], [], []
    for e in episodes(policy, "train"):
        if e["task_id"] in val: continue
        pos, f = load_feats(e)
        for j, y in samples(e, labels, rng):
            if j not in pos: continue
            X.append(f[pos[j]]); Y.append(y); B.append(e["base"])
    return torch.tensor(np.stack(X)), torch.tensor(Y, dtype=torch.float32), torch.tensor(B)


def prec_at_recall(sc, y):
    """max recall with precision >= 0.9, and precision at recall >= 0.6"""
    o = np.argsort(-sc); y = y[o]; tp = np.cumsum(y); k = np.arange(1, len(y) + 1)
    prec, rec = tp / k, tp / max(y.sum(), 1)
    r90 = rec[prec >= 0.9].max() if (prec >= 0.9).any() else 0.0
    p60 = prec[rec >= 0.6].max() if (rec >= 0.6).any() else 0.0
    return r90, p60


def auroc(s, y):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--policy"); ap.add_argument("--labels", default="main")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    rng = np.random.default_rng(0); torch.manual_seed(0)
    val = val_instances()
    X, Y, B = build(a.policy, a.labels, val, rng)
    print(f"[{a.policy}/{a.labels}] train samples {len(Y)} pos {int(Y.sum())} ({Y.mean():.2f})", flush=True)
    m = Head().cuda(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    n = len(Y); steps = a.epochs * ((n + 255) // 256); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps)
    for ep in range(a.epochs):
        perm = torch.randperm(n); tot = 0
        m.train()
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = F.binary_cross_entropy_with_logits(m(X[idx].cuda(), B[idx].cuda()), Y[idx].cuda())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item() * len(idx)
        if ep % 10 == 9 or ep == a.epochs - 1: print(f"  epoch {ep+1} loss {tot/n:.4f}", flush=True)
    (V / "models").mkdir(exist_ok=True)
    torch.save(dict(state=m.state_dict(), policy=a.policy, labels=a.labels), V / "models" / f"{a.policy}_{a.labels}.pt")
    # go/no-go on validation final frames (source policy) + diagnostics
    m.eval()
    for pol in ("fastwam", "pi05"):
        fin, yf, sfirst, und_pairs = [], [], [], []
        for e in episodes(pol, "train"):
            if e["task_id"] not in val: continue
            if not (V / "feats" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz").exists(): continue
            pos, f = load_feats(e)
            with torch.no_grad():
                keys = [699] + ([e["first_success_step"]] if 0 < e["first_success_step"] <= 699 and e["first_success_step"] in pos else [])
                p = torch.sigmoid(m(torch.tensor(f[[pos[k] for k in keys]]).cuda(), torch.full((len(keys),), e["base"]).cuda())).cpu().numpy()
            fin.append(p[0]); yf.append(int(e["success_at_end"]))
            if len(keys) > 1 and e["success_once"] and not e["success_at_end"]: und_pairs.append(p[1] > p[0])
        fin, yf = np.array(fin), np.array(yf)
        r90, p60 = prec_at_recall(fin, yf)
        tag = "SOURCE" if pol == a.policy else "transfer"
        print(f"  val final frames [{pol} {tag}] n={len(yf)} pos={yf.sum()} AUROC {auroc(fin, yf):.3f} | recall@prec>=0.9 {r90:.2f} | "
              f"prec@recall>=0.6 {p60:.2f} | GO={r90 >= 0.6} | undone eps: s-frame > undone final {np.mean(und_pairs) if und_pairs else float('nan'):.2f} (n={len(und_pairs)})", flush=True)


if __name__ == "__main__":
    main()
