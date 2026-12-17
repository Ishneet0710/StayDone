"""Fit one critic from cached causal features. Development training only."""
import argparse
from pathlib import Path
import numpy as np
import torch
from model import Handoff, objective


def batch(path):
    with np.load(path, allow_pickle=False) as data:
        ids = data["layout"]
        h, g, u, v, y = [torch.from_numpy(data[k]).float()
                         for k in ("history", "goals", "controls", "valid", "ordered")]
        r, d = [torch.from_numpy(data[k]) for k in ("remaining", "idle")]
    n = len(ids)
    if (n < 1 or ids.ndim != 1 or len(set(ids.tolist())) != n or ids.dtype.kind != "U"
            or any(not x for x in ids)):
        raise ValueError("expected one nonempty string id per independent layout")
    if (h.ndim != 3 or g.ndim != 3 or u.ndim != 3 or len(h) != n or
            g.shape[:2] != (n, 2) or u.shape[:2] != (n, 5) or v.shape != (n, 4)
            or y.shape != (n, 4, 2, 4) or r.shape != (n,) or d.shape != (n,)):
        raise ValueError("bad feature cache layout")
    if not all(torch.isfinite(t).all() for t in (h, g, u, v, y)):
        raise ValueError("non-finite cache")
    if r.dtype != torch.int64 or d.dtype != torch.int64 or (r <= 0).any():
        raise ValueError("fit only nonempty tails, with int64 lengths")
    return set(ids.tolist()), (h, g, u, r, d, v, y)


def inputs(tensors, variant):
    h, g, u, r, d = tensors[:5]
    if variant == "blind":
        g = torch.zeros_like(g)
    if variant == "clock":
        u = torch.zeros_like(u)
    return h, g, u, r, d


def fit(args):
    ids, train = batch(args.train)
    held, dev = batch(args.dev)
    if ids & held:
        raise ValueError("layout shared by train and development")
    torch.manual_seed(args.seed)
    dims = [x.shape[-1] for x in train[:3]]
    net = Handoff(*dims).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    weight = float(args.variant == "full")
    best = float("inf")
    dev = tuple(x.to(args.device) for x in dev)
    with args.out.open("xb") as out:
        for epoch in range(30):
            net.train()
            for idx in torch.randperm(len(ids)).split(64):
                t = tuple(x[idx].to(args.device) for x in train)
                loss = objective(net(*inputs(t, args.variant)), *t[-2:], contrast=weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            net.eval()
            with torch.no_grad():
                outputs = net(*inputs(dev, args.variant))
                objective(outputs, *dev[-2:], contrast=0.0)  # verify label invariants
                brier = (outputs[-1] - dev[-1].mean(1)).square().mean().item()
            print(f"epoch={epoch+1} dev_brier={brier:.6f}", flush=True)
            if brier < best:
                best, best_epoch = brier, epoch + 1
                state = {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}
        if not np.isfinite(best):
            raise ValueError("no finite validation score")
        torch.save(dict(model=state, dims=dims, variant=args.variant, seed=args.seed,
                        epoch=best_epoch, dev_brier=best), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("dev", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1712)
    parser.add_argument("--variant", choices=["full", "plain", "blind", "clock"], default="full")
    fit(parser.parse_args())
