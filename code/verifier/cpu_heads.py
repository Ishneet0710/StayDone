"""CPU training of StayDone-recipe heads on cached DINOv2 features for the Jiafei-level review analyses.
Same recipe as crossfit2 'dense' (every stored check labelled by the per-step flag, 5 instance folds, 30 epochs AdamW 3e-4, attention
pooling, 5-head-mean deployment, crossfit2 STOP-rule search, grid-objective acceptor thresholds for the clock and own stoppers).
Variants:
  text      : task-ID query/bias replaced by a frozen instruction-text embedding (FastWAM's umt5-xxl tokens of the episode's own
              instruction, mean-pooled, 4096-d -> linear query + linear bias); per-policy training
  pooled    : one head trained on BOTH policies' training rollouts (task-ID readout); rules/thresholds fit per policy on its OOF
  budget_N  : task-stratified nested subset of N training instances (17/34/90/179) of one policy; folds = the global folds restricted
usage: python cpu_heads.py VARIANT [POLICY]  -> verifier/cpu_heads/<variant>[_<pol>]_{locked.json,fresh_logits_<pol>.json,oof_<pol>.json}"""
import json, sys, hashlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from train_head import Head
from crossfit2 import select, items_of, CHECKS, valid_trace
from crossfit_alt import acc_thr, stop_of as _stop_of
torch.set_num_threads(int(__import__("os").environ.get("NTHREADS", "8")))
VAR = sys.argv[1]; POLS = [sys.argv[2]] if len(sys.argv) > 2 else ["fastwam", "pi05"]
OUT = V / "cpu_heads"; OUT.mkdir(exist_ok=True)
FOLDS = json.loads((V / "crossfit" / "folds.json").read_text())
TRAINF = list(range(0, 700, 10)) + [699]; SCOREF = CHECKS + [520, 699]
TXT = Path("/mnt/nas/ishneet/qplan/data/features/text_umt5")


def text_emb(instr):
    d = torch.load(TXT / (hashlib.sha1(instr.encode()).hexdigest() + ".pt"), map_location="cpu")
    x = d["emb"] if isinstance(d, dict) else d
    return x.float().mean(0).numpy()


def instr_of(e):
    z = np.load(e["npz"], allow_pickle=True)
    if "instruction" in z.files: return str(z["instruction"])
    return json.loads(str(z["meta"]))["instruction"]


class TextHead(Head):
    def __init__(self):
        super().__init__(); self.tq = nn.Linear(4096, 256); self.tb = nn.Linear(4096, 1); self.tn = nn.LayerNorm(4096)
    def forward(self, x, b, t):
        h = self.proj(self.ln(x.float())) + self.pos; t = self.tn(t)
        q = self.tq(t)[:, None]; p, _ = self.attn(q, h, h)
        return self.mlp(torch.cat([p[:, 0], q[:, 0]], -1))[:, 0] + self.tb(t)[:, 0]


def load(pol, split, keep=None):
    D = []
    for e in episodes(pol, split):
        if keep is not None and e["task_id"] not in keep: continue
        tr = valid_trace(e) if split == "train" else trace(e)
        fp = V / "feats" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz"
        if tr is None or not fp.exists(): continue
        z = np.load(fp); pos = {int(i): k for k, i in enumerate(z["idx"])}; f = z["feat"]
        d = dict(key=(e["task_id"], e["trial"]), pol=pol, base=e["base"], tr=tr,
                 X=f[[pos[t] for t in TRAINF]], Y=np.array([0.0 if t == 0 else float(tr[t - 1]) for t in TRAINF], np.float32), S=f[[pos[t] for t in SCOREF]])
        if VAR == "text": d["T"] = text_emb(instr_of(e))
        D.append(d)
    return D


def fwd(m, X, B, T):
    return m(X, B, T) if VAR == "text" else m(X, B)


def train(D, epochs=30):
    torch.manual_seed(0)
    X = torch.tensor(np.concatenate([d["X"] for d in D])); Y = torch.tensor(np.concatenate([d["Y"] for d in D]))
    B = torch.tensor(np.concatenate([np.full(len(d["Y"]), d["base"]) for d in D]))
    T = torch.tensor(np.concatenate([np.repeat(d["T"][None], len(d["Y"]), 0) for d in D])) if VAR == "text" else None
    m = TextHead() if VAR == "text" else Head(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    n = len(Y); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * ((n + 255) // 256))
    for ep in range(epochs):
        perm = torch.randperm(n); m.train()
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = F.binary_cross_entropy_with_logits(fwd(m, X[idx], B[idx], T[idx] if T is not None else None), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m.eval()


@torch.no_grad()
def score(ms, D):
    out = {}
    for d in D:
        x = torch.tensor(d["S"]); b = torch.full((len(SCOREF),), d["base"])
        t = torch.tensor(np.repeat(d["T"][None], len(SCOREF), 0)) if VAR == "text" else None
        out[d["key"]] = dict(zip(SCOREF, torch.stack([fwd(m, x, b, t) for m in ms]).mean(0).numpy().tolist()))
    return out


def subset(n):
    rng = np.random.default_rng(20261125); order = {}
    for b in range(10):
        ids = sorted(r["task_id"] for r in SPLIT["train"] if r["base"] == b); rng.shuffle(ids)
        for j, t in enumerate(ids): order[t] = (j + 0.5) / len(ids)
    ranked = sorted(order, key=lambda t: (order[t], t)); return set(ranked[:n])


_CACHE = {}


def fit_eval(pol, Dt, Df, tag):
    L = json.loads((V / "crossfit2" / "locked_v3.json").read_text())
    if tag in _CACHE: oof_all, ms = _CACHE[tag]
    else:
        oof_all, ms = {}, []
        for f in range(5):
            trn = [d for d in Dt if FOLDS[str(d["key"][0])] != f]; te = [d for d in Dt if FOLDS[str(d["key"][0])] == f]
            m = train(trn); ms.append(m)
            for d in te: oof_all[(d["pol"], d["key"])] = score([m], [d])[d["key"]]
        _CACHE[tag] = (oof_all, ms)
    oof = {k: v for (p_, k), v in oof_all.items() if p_ == pol}
    Dt_p = [d for d in Dt if d["pol"] == pol]; oofp = {d["key"]: oof[d["key"]] for d in Dt_p}
    rule, _ = select({k: {t: v for t, v in s.items()} for k, s in oofp.items()}, items_of([dict(d, e=None) for d in Dt_p], oofp))
    TRt = {d["key"]: d["tr"] for d in Dt_p}; inst = sorted({i for (i, j) in TRt if all((i, jj) in TRt for jj in range(3))})
    perT = {int(b): int(T) for b, T in L["addendum"]["pertask_fixed_T"][pol].items()}
    st = lambda lg: _stop_of(lg, rule)
    lock = dict(rule=rule, acc_thr_clock=acc_thr(oofp, TRt, {k: perT[BASE[k[0]]] for k in TRt}, inst),
                acc_thr_own=acc_thr(oofp, TRt, {k: st(oofp[k]) for k in TRt}, inst), n_train_eps=len(Dt), n_train_eps_policy=len(Dt_p))
    dep = score(ms, Df)
    json.dump({f"{k[0]}_{k[1]}": {str(t): v for t, v in d.items()} for k, d in dep.items()}, open(OUT / f"{tag}_fresh_logits_{pol}.json", "w"))
    return lock


def main():
    lock = {}
    if VAR == "pooled":
        Dt = load("fastwam", "train") + load("pi05", "train")
        for pol in ("fastwam", "pi05"):
            lock[pol] = fit_eval(pol, Dt, load(pol, "fresh"), "pooled"); print(pol, lock[pol], flush=True)
        json.dump(lock, open(OUT / "pooled_locked.json", "w"), indent=1); return
    for pol in POLS:
        keep = subset(int(VAR.split("_")[1])) if VAR.startswith("budget_") else None
        Dt = load(pol, "train", keep); Df = load(pol, "fresh")
        tag = VAR if not VAR.startswith("budget_") else VAR
        lock[pol] = fit_eval(pol, Dt, Df, tag); print(pol, VAR, lock[pol], flush=True)
        json.dump(lock, open(OUT / f"{tag}_{pol}_locked.json", "w"), indent=1)


if __name__ == "__main__":
    main()
