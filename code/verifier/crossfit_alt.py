"""(b) Fair label-matched control: the SAME StayDone recipe (dense per-step-flag labels on every stored check, 5 instance folds, 30 epochs
AdamW 3e-4, attention pooling with a base-task query + task bias, 5-fold mean logit at deployment, crossfit2 STOP-rule search, grid-style
acceptor thresholds) on other inputs:
  siglip        : frozen SigLIP-2 base (google/siglip2-base-patch16-224), agentview + wrist, MAP token + 4x4 pooled patches (34 x 768)
  proprio       : proprio only, no image: [eef pos (3), eef axis-angle (3), gripper qpos (2)] at the current step (1 token; the rollouts
                  logged no joint state). FastWAM logs proprio every 4 steps -> nearest stored step <= t (<= 3 steps stale).
  proprio_delta : proprio + its change over the last 10 steps (2 tokens)
usage: python crossfit_alt.py INPUT  -> verifier/crossfit_alt/<INPUT>_{locked.json,fresh_logits_<pol>.json,oof_<pol>.json}"""
import json, sys, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from train_head import Head
from crossfit2 import select, items_of, first_fire, CHECKS, valid_trace, GRID
torch.set_num_threads(4)
INP = sys.argv[1] if len(sys.argv) > 1 else ""; OUT = V / "crossfit_alt"; OUT.mkdir(exist_ok=True)
FOLDS = json.loads((V / "crossfit" / "folds.json").read_text()); DEV = "cuda" if torch.cuda.is_available() else "cpu"
TRAINF = list(range(0, 700, 10)) + [699]; SCOREF = CHECKS + [520, 699]; ORD = list(itertools.permutations(range(3)))


class PHead(Head):
    def __init__(self, in_dim, ntok):
        super().__init__(ntok=ntok); self.ln = nn.LayerNorm(in_dim); self.proj = nn.Linear(in_dim, 256)


def proprio(e):
    z = np.load(e["npz"], allow_pickle=True)
    if "proprio" in z.files:
        t, p = z["t"], z["proprio"]
        return lambda f: p[np.searchsorted(t, f, side="right") - 1]
    st = z["state"]; return lambda f: st[min(f, len(st) - 1)]


def ep_inputs(e):
    if INP == "siglip":
        fp = V / "feats_siglip" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz"
        if not fp.exists(): return None
        z = np.load(fp); pos = {int(i): k for k, i in enumerate(z["idx"])}
        return lambda f: z["feat"][pos[f]] if f in pos else None
    g = proprio(e)
    if INP == "proprio": return lambda f: g(f)[None].astype(np.float32)
    return lambda f: np.stack([g(f), g(f) - g(max(0, f - 10))]).astype(np.float32)


def load(pol, split):
    D = []
    for e in episodes(pol, split):
        tr = valid_trace(e) if split == "train" else trace(e)
        fx = ep_inputs(e)
        if tr is None or fx is None: continue
        d = dict(key=(e["task_id"], e["trial"]), base=e["base"], tr=tr)
        d["X"] = np.stack([fx(f) for f in TRAINF]); d["Y"] = np.array([0.0 if f == 0 else float(tr[f - 1]) for f in TRAINF], np.float32)
        d["S"] = np.stack([fx(f) for f in SCOREF]); D.append(d)
    return D


def mk():
    if INP == "siglip": return Head()
    return PHead(8, 1 if INP == "proprio" else 2)


def train(D, epochs=30):
    torch.manual_seed(0)
    X = torch.tensor(np.concatenate([d["X"] for d in D])).float(); Y = torch.tensor(np.concatenate([d["Y"] for d in D]))
    B = torch.tensor(np.concatenate([np.full(len(d["Y"]), d["base"]) for d in D]))
    m = mk().to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    n = len(Y); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * ((n + 255) // 256))
    for ep in range(epochs):
        perm = torch.randperm(n); m.train()
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = F.binary_cross_entropy_with_logits(m(X[idx].to(DEV), B[idx].to(DEV)), Y[idx].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m.eval()


@torch.no_grad()
def score(ms, D):
    out = {}
    for d in D:
        x = torch.tensor(d["S"]).float().to(DEV); b = torch.full((len(SCOREF),), d["base"]).to(DEV)
        out[d["key"]] = dict(zip(SCOREF, torch.stack([m(x, b) for m in ms]).mean(0).cpu().numpy().tolist()))
    return out


def stop_of(lg, rule):
    if rule["k"] == 0: return 520
    sc = np.array([lg[t] for t in CHECKS]); j = int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0])
    return CHECKS[j] if j < len(CHECKS) else 520


def acc_thr(S, TR, tau, inst):
    """grid objective: max order-averaged success on training triples, ties -> fewer attempts"""
    vals = np.unique(np.quantile([S[(i, j)][tau[(i, j)]] for i in inst for j in range(3)], np.linspace(0, 1, 401)))
    best = None
    for thr in np.concatenate([[np.inf], vals[::-1]]):
        ys, at = [], []
        for o in ORD:
            for i in inst:
                for n, j in enumerate(o):
                    if S[(i, j)][tau[(i, j)]] > thr or n == 2: break
                ys.append(TR[(i, j)][tau[(i, j)] - 1]); at.append(n + 1)
        c = (round(np.mean(ys), 12), -np.mean(at))
        if best is None or c > best: best, bt = c, thr
    return float(bt)


def main():
    lock = {}
    L = json.loads((V / "crossfit2" / "locked_v3.json").read_text())
    for pol in ("fastwam", "pi05"):
        Dt = load(pol, "train"); Df = load(pol, "fresh"); oof, ms = {}, []
        for f in range(5):
            m = train([d for d in Dt if FOLDS[str(d["key"][0])] != f]); ms.append(m); oof.update(score([m], [d for d in Dt if FOLDS[str(d["key"][0])] == f]))
        dep = score(ms, Df)
        rule, _ = select(oof, items_of([dict(d, e=None) for d in Dt], oof))
        TRt = {d["key"]: d["tr"] for d in Dt}
        inst_t = sorted({i for (i, j) in TRt if all((i, jj) in TRt for jj in range(3))})
        perT = {int(b): int(T) for b, T in L["addendum"]["pertask_fixed_T"][pol].items()}
        tau_clock = {k: perT[BASE[k[0]]] for k in TRt}; tau_own = {k: stop_of(oof[k], rule) for k in TRt}
        lock[pol] = dict(rule=rule, acc_thr_clock=acc_thr(oof, TRt, tau_clock, inst_t), acc_thr_own=acc_thr(oof, TRt, tau_own, inst_t),
                         n_train=len(Dt), n_fresh=len(Df))
        print(pol, INP, lock[pol], flush=True)
        json.dump({f"{k[0]}_{k[1]}": {str(t): v for t, v in d.items()} for k, d in dep.items()}, open(OUT / f"{INP}_fresh_logits_{pol}.json", "w"))
        json.dump({f"{k[0]}_{k[1]}": {str(t): v for t, v in d.items()} for k, d in oof.items()}, open(OUT / f"{INP}_oof_{pol}.json", "w"))
    json.dump(lock, open(OUT / f"{INP}_locked.json", "w"), indent=1)


if __name__ == "__main__":
    main()
