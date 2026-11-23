"""Train the Q-network: HL-Gauss CE to SARSA chunk targets with an EMA target network.

Offline (demos only):
  CUDA_VISIBLE_DEVICES=<g> python scripts/train_q.py --out data/q_ckpts/offline --steps 12000
Round update (Q-only, half demos / half rollouts per minibatch, warm start from the previous Q):
  python scripts/train_q.py --out data/q_ckpts/oracle_r1 --init data/q_ckpts/offline/q_final.pt \
      --rollouts data/rollouts/oracle_r1 --steps 200

Each step: y = R + (1 - terminal) * gamma^dt * E[Qbar(s', c')]  (Qbar = EMA target, eta = 0.005; c' = the chunk
the behaviour policy executed at the next record), loss = CE(softmax(Q(s, c)), HLGauss(y)).
Diagnostics on held-out demo episodes (meta.split == "val"): MAE / Spearman of Q vs the Monte-Carlo return, and
whether Q(s, demo chunk) > Q(s, alternative chunk) for alternatives = uniform-random chunk, another record's chunk,
and the demo chunk with the gripper channel flipped.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qplan.buffer import Buffer
from qplan.episodes import DATA_ROOT, list_episodes, load_episode
from qplan.features import TextCache
from qplan.hlgauss import HLGauss
from qplan.qnet import QNet
from qplan.returns import make_reward_fn


def split_paths(roots, split=None):
    out = []
    for r in roots:
        for p in list_episodes(r):
            if split is None or load_episode(p, images=False)[1].get("split", "train") == split:
                out.append(p)
    return out


def cat_parts(parts):
    """Concatenate (tok, txt, pad, chunk) tuples from different buffers; text is right-padded to a common length."""
    L = max(p[1].shape[1] for p in parts)
    txt, pad = [], []
    for p in parts:
        d = L - p[1].shape[1]
        txt.append(torch.nn.functional.pad(p[1], (0, 0, 0, d)))
        pad.append(torch.nn.functional.pad(p[2], (0, d), value=True))
    return [torch.cat([p[0] for p in parts]), torch.cat(txt), torch.cat(pad), torch.cat([p[3] for p in parts])]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def diagnostics(q, hl, buf: Buffer, device, n_max=2048, seed=0) -> dict:
    q.eval()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(buf.M, generator=g)[: min(n_max, buf.M)].to(device)
    tok, txt, pad, chunk = buf.gather(idx)
    B = idx.shape[0]

    def V(ch):
        vals = []
        for i in range(0, B, 512):
            vals.append(hl.value(q(tok[i:i + 512], txt[i:i + 512], pad[i:i + 512], ch[i:i + 512])))
        return torch.cat(vals)
    v_demo = V(chunk)
    gen = torch.Generator(device=device).manual_seed(seed)
    rnd = (torch.rand(chunk.shape, generator=gen, device=device) * 2 - 1) * torch.tensor(
        [0.9375] * 3 + [0.375] * 3 + [1.0], device=device)
    rnd[..., -1] = torch.where(torch.rand(chunk.shape[:2], generator=gen, device=device)[..., None] > 0.5, 1.0, -1.0)[..., 0]
    perm = torch.randperm(B, generator=torch.Generator().manual_seed(seed + 1)).to(device)
    flip = chunk.clone(); flip[..., -1] = -flip[..., -1]
    out = {"n": B}
    mc = buf.mc[idx].cpu().numpy(); vd = v_demo.cpu().numpy()
    out["q_mean"] = float(vd.mean()); out["mc_mean"] = float(mc.mean())
    out["mae_vs_mc"] = float(np.abs(vd - mc).mean()); out["spearman_vs_mc"] = spearman(vd, mc)
    for name, alt in (("uniform", rnd), ("shuffled", chunk[perm]), ("gripflip", flip)):
        va = V(alt)
        out[f"q_{name}"] = float(va.mean())
        out[f"acc_demo_gt_{name}"] = float((v_demo > va).float().mean())
    out["finite"] = bool(torch.isfinite(v_demo).all())
    q.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--demos", nargs="*", default=[str(DATA_ROOT / "demos/libero10")])
    ap.add_argument("--rollouts", nargs="*", default=[])
    ap.add_argument("--reward", default="oracle")
    ap.add_argument("--init", default="")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--ema", type=float, default=0.005)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--demo_frac", type=float, default=0.5, help="fraction of each batch from demos when rollouts exist")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = args.device
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    reward_fn = make_reward_fn(args.reward)
    tc = TextCache()
    t0 = time.time()
    demo_train = Buffer(split_paths(args.demos, "train"), reward_fn, args.gamma, tc).to(dev)
    demo_val = Buffer(split_paths(args.demos, "val"), reward_fn, args.gamma, tc).to(dev)
    roll = Buffer(split_paths(args.rollouts), reward_fn, args.gamma, tc).to(dev) if args.rollouts else None
    if roll is not None and roll.M == 0:
        roll = None
    info = {"demo_train": demo_train.summary(), "demo_val": demo_val.summary(),
            "rollouts": roll.summary() if roll else None, "load_s": time.time() - t0, "args": vars(args)}
    print(json.dumps(info, indent=1), flush=True)

    hl = HLGauss(101).to(dev)
    if args.init:
        ck = torch.load(args.init, map_location="cpu")
        q = QNet(**ck["qnet_cfg"]).to(dev)
        q.load_state_dict(ck["online"])
        q_t = QNet(**ck["qnet_cfg"]).to(dev)
        q_t.load_state_dict(ck["target"])
        opt = torch.optim.AdamW(q.parameters(), lr=args.lr, weight_decay=args.wd)
        opt.load_state_dict(ck["opt"])
        step0 = int(ck["step"])
        history = ck.get("history", [])
    else:
        q = QNet(d=args.d, layers=args.layers, heads=args.heads).to(dev)
        q_t = copy.deepcopy(q)
        opt = torch.optim.AdamW(q.parameters(), lr=args.lr, weight_decay=args.wd)
        step0, history = 0, []
    for p in q_t.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in q.parameters())
    print(f"QNet trainable params: {n_params/1e6:.1f}M", flush=True)
    q.train(); q_t.eval()

    def batch_from(buf, n):
        idx = torch.randint(0, buf.M, (n,), device=dev)
        tok, txt, pad, ch = buf.gather(idx)
        nidx = buf.next[idx]
        ntok, ntxt, npad, nch = buf.gather(nidx)
        return (tok, txt, pad, ch), (ntok, ntxt, npad, nch), buf.R[idx], buf.disc[idx], buf.term[idx]

    def save(path, step):
        torch.save({"online": q.state_dict(), "target": q_t.state_dict(), "opt": opt.state_dict(), "step": step,
                    "qnet_cfg": q.cfg, "history": history, "args": vars(args), "data": info}, path)

    log = open(out / "train_log.jsonl", "a")
    t_start = time.time()
    losses = []
    for s in range(1, args.steps + 1):
        if roll is None:
            parts = [batch_from(demo_train, args.bs)]
        else:
            nd = int(round(args.bs * args.demo_frac))
            parts = [batch_from(demo_train, nd), batch_from(roll, args.bs - nd)]
        cur = cat_parts([p[0] for p in parts])
        nxt = cat_parts([p[1] for p in parts])
        R = torch.cat([p[2] for p in parts]); disc = torch.cat([p[3] for p in parts]); term = torch.cat([p[4] for p in parts])
        with torch.no_grad(), torch.autocast(dev.split(":")[0], dtype=torch.bfloat16, enabled=dev != "cpu"):
            v_next = hl.value(q_t(*nxt))
        y = (R + (~term).float() * disc * v_next.float()).clamp(0, 1)
        with torch.autocast(dev.split(":")[0], dtype=torch.bfloat16, enabled=dev != "cpu"):
            logits = q(*cur)
        loss = hl.loss(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(q.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pt, po in zip(q_t.parameters(), q.parameters()):
                pt.lerp_(po, args.ema)
        losses.append(loss.item())
        if not np.isfinite(losses[-1]):
            raise SystemExit(f"non-finite loss at step {s}")
        gstep = step0 + s
        if s % 100 == 0 or s == args.steps:
            rec = {"step": gstep, "loss": float(np.mean(losses[-100:])), "grad_norm": float(gn),
                   "y_mean": float(y.mean()), "v_next_mean": float(v_next.mean()), "s_per_step": (time.time() - t_start) / s}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if s % args.eval_every == 0 or s == args.steps:
            d = {"step": gstep, "val_demo": diagnostics(q, hl, demo_val, dev)}
            if roll is not None:
                d["rollouts"] = diagnostics(q, hl, roll, dev)
            history.append(d)
            log.write(json.dumps(d) + "\n"); log.flush()
            print(json.dumps(d), flush=True)
    save(out / "q_final.pt", step0 + args.steps)
    (out / "summary.json").write_text(json.dumps({"data": info, "final": history[-1] if history else None,
                                                  "params_M": n_params / 1e6,
                                                  "train_s": time.time() - t_start}, indent=1))
    print("saved", out / "q_final.pt")


if __name__ == "__main__":
    main()
