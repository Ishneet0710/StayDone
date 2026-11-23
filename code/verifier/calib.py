"""Calibration of the deployed 5-head mean vs the single-fold out-of-fold logits the rules/thresholds were tuned on.
Fact check: crossfit2.py selects the STOP rule and RETRY threshold on OOF logits (each training episode scored by the ONE fold head that
did not see its instance); grid.py fits acceptor thresholds on the same single-head OOF logits; deployment (apply2/grid/fresh) uses the
MEAN of the 5 fold heads' logits. A training-side mean-of-5 is not out-of-fold (4 of 5 heads saw the instance), so the scale difference
is measured (i) on training: single OOF logit vs mean of the other... not possible -> use the 4 in-fold heads only as a contrast, and
(ii) on fresh data, where all 5 heads are out-of-sample: single-head vs mean-of-5 logits and the locked STOP rule replayed with each
single head."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from grid import models, FR, DEV
from crossfit2 import first_fire, CHECKS
L = json.loads((V / "crossfit2" / "locked_v3.json").read_text())
for pol in ("fastwam", "pi05"):
    ms = models(pol); rule = L[pol]["rule"]
    single, mean, ys, Ts = [], [], [], []
    stops = {f: [] for f in range(6)}
    for e in episodes(pol, "fresh"):
        fp = V / "feats" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz"; z = np.load(fp); pos = {int(i): k for k, i in enumerate(z["idx"])}
        x = torch.tensor(z["feat"][[pos[t] for t in FR]]).to(DEV); b = torch.full((len(FR),), e["base"]).to(DEV)
        with torch.no_grad(): lg = torch.stack([m(x, b) for m in ms]).cpu().numpy()   # [5, len(FR)]
        tr = trace(e); single.append(lg[:, :len(CHECKS)]); mean.append(lg[:, :len(CHECKS)].mean(0)); ys.append([tr[t - 1] for t in CHECKS])
        for f in range(6):
            sc = lg[f, :len(CHECKS)] if f < 5 else lg[:, :len(CHECKS)].mean(0)
            j = int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0]); t = CHECKS[j] if j < len(CHECKS) else 520
            stops[f].append((bool(tr[t - 1]), bool(tr[519]), t, e["trial"]))
    S = np.concatenate([s.T for s in single]); M = np.concatenate(mean); Y = np.concatenate(ys).astype(bool)
    print(f"\n[{pol}] fresh checks n={len(M)}; locked STOP k={rule['k']} thr={rule['thr']}")
    print(f"  logit std: single heads {S.std(0).round(2).tolist()} vs 5-mean {M.std():.2f}; mean |single − 5-mean| {np.abs(S - M[:, None]).mean():.2f}")
    print(f"  fraction of checks above thr: single heads {[(S[:, f] > rule['thr']).mean().round(4) for f in range(5)]} vs 5-mean {(M > rule['thr']).mean():.4f}")
    print(f"  among not-successful checks above thr: single {[((S[:, f] > rule['thr']) & ~Y).mean().round(4) for f in range(5)]} vs mean {((M > rule['thr']) & ~Y).mean():.4f}")
    for f in range(6):
        r = [x for x in stops[f] if x[3] == 0]; y = np.array([a for a, *_ in r]); b_ = np.array([c for _, c, *_ in r])
        print(f"  locked STOP with {'single fold head %d' % f if f < 5 else '5-head MEAN (deployed)'} on fresh att 1: {100*y.mean():.2f} vs 520 {100*b_.mean():.2f} ({100*(y.mean()-b_.mean()):+.2f}; "
              f"{int((y & ~b_).sum())}/{int((~y & b_).sum())}; steps {np.mean([t for *_, t, _ in r]):.0f})")
