"""STOPPER x ACCEPTOR grid (locked_v3). Horizon 520. Order-averaged triples.
  python grid.py fit    -> thresholds from TRAINING triples (OOF verifier logits / OOF stop times; Robometer on training prefixes)
                           -> crossfit2/grid_thresholds.json
  python grid.py apply SPLIT  -> report on SPLIT (fresh) with the fitted thresholds"""
import json, sys, itertools
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from train_head import Head
from crossfit2 import first_fire, CHECKS, valid_trace
L = json.loads((V / "crossfit2" / "locked_v3.json").read_text()); FOLDS = json.loads((V / "crossfit" / "folds.json").read_text())
ORD = list(itertools.permutations(range(3))); FR = CHECKS + [520]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STOPPERS = ["fixed520", "pertaskT", "verifier"]; ACC = ["blind", "robometer_succ", "robometer_prog", "verifier"]


def models(pol):
    ms = []
    for f in range(5):
        m = Head().to(DEV); m.load_state_dict(torch.load(V / "models" / f"cf2_{pol}_dense_fold{f}.pt", map_location=DEV)["state"]); ms.append(m.eval())
    return ms


@torch.no_grad()
def logit_table(pol_head, pol_data, split):
    ms = models(pol_head); out = {}; tr = {}
    for e in episodes(pol_data, split):
        t_ = valid_trace(e) if split == "train" else trace(e)
        fp = V / "feats" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz"
        if t_ is None or not fp.exists(): continue
        z = np.load(fp); pos = {int(i): k for k, i in enumerate(z["idx"])}
        x = torch.tensor(z["feat"][[pos[t] for t in FR]]).to(DEV); b = torch.full((len(FR),), e["base"]).to(DEV)
        if split == "train" and pol_head == pol_data:
            lg = ms[FOLDS[str(e["task_id"])]](x, b).cpu().numpy()          # out-of-fold
        else:
            lg = torch.stack([m(x, b) for m in ms]).mean(0).cpu().numpy()
        key = (e["task_id"], e["trial"]); out[key] = dict(zip(FR, lg.tolist())); tr[key] = t_
    return out, tr


def rbm(pol, split, key, cut, comp):
    f = V / "robometer_prefix" / RUNS[(pol, split)] / f"task{key[0]}_trial{key[1]}_c{cut}.json"
    return json.loads(f.read_text())["comps"][comp] if f.exists() else None


def stop_time(pol, s, key, lg):
    if s == "fixed520": return 520
    if s == "pertaskT": return int(L["addendum"]["pertask_fixed_T"][pol][str(BASE[key[0]])])
    rule = L[pol]["rule"]; sc = np.array([lg[key][t] for t in CHECKS]); j = int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0])
    return CHECKS[j] if j < len(CHECKS) else 520


def acc_score(pol, split, a, key, tau, lg):
    if a == "blind": return np.inf
    if a == "verifier": return lg[key][tau]
    return rbm(pol, split, key, tau, "succ_last" if a == "robometer_succ" else "prog_last")


def run(A, tr, tau, inst, thr):
    res, att, steps, per = [], [], [], {}; rs = sp = 0
    for o in ORD:
        for i in inst:
            st = 0
            for a_, j in enumerate(o):
                st += tau[(i, j)]
                if A[(i, j)] > thr or a_ == 2: y = bool(tr[(i, j)][tau[(i, j)] - 1]); break
            f = bool(tr[(i, o[0])][519])
            res.append(y); att.append(a_ + 1); steps.append(st); per[i] = per.get(i, 0) + (float(y) - float(f)) / 6
            rs += (y and not f); sp += (f and not y)
    run.rs, run.sp = rs / 6, sp / 6
    return np.mean(res), np.mean(att), np.mean(steps), per


def cell_data(pol, split, s, a, lg, tr):
    tau = {k: stop_time(pol, s, k, lg) for k in tr}
    A = {k: acc_score(pol, split, a, k, tau[k], lg) for k in tr}
    inst = sorted({i for (i, j) in tr if all((i, jj) in tr and A.get((i, jj)) is not None for jj in range(3))})
    return tau, A, inst


def fit():
    TH = {}
    for pol in ("fastwam", "pi05"):
        lg, tr = logit_table(pol, pol, "train")
        for s in STOPPERS:
            for a in ACC:
                tau, A, inst = cell_data(pol, "train", s, a, lg, tr)
                if a == "blind": TH[f"{pol}|{s}|{a}"] = dict(thr=-np.inf, n=len(inst)); continue
                vals = np.unique(np.quantile([A[(i, j)] for i in inst for j in range(3)], np.linspace(0, 1, 401)))
                best = None
                for thr in np.concatenate([[np.inf], vals[::-1]]):
                    r, at, st, _ = run(A, tr, tau, inst, thr); c = (round(r, 12), -at)
                    if best is None or c > best: best, bt, bs = c, thr, (r, at, st)
                TH[f"{pol}|{s}|{a}"] = dict(thr=float(bt), n=len(inst), train_succ=float(bs[0]), train_att=float(bs[1]), train_steps=float(bs[2]))
                print(pol, s, a, TH[f"{pol}|{s}|{a}"], flush=True)
    json.dump(TH, open(V / "crossfit2" / "grid_thresholds.json", "w"), indent=1)


def apply(split):
    TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text()); out = []
    for pol in ("fastwam", "pi05"):
        lg, tr = logit_table(pol, pol, split)
        base_inst = sorted({i for (i, j) in tr if all((i, jj) in tr for jj in range(3))})
        first = np.mean([tr[(i, j)][519] for i in base_inst for j in range(3)])
        orc = np.mean([max(tr[(i, j)][519] for j in range(3)) for i in base_inst])
        out.append(f"\n## [{pol}] {split}, {len(base_inst)} instances x 3 attempts, horizon 520: order-averaged first attempt at 520 {100*first:.1f}, oracle any-of-3 {100*orc:.1f}")
        cells = {}
        for s in STOPPERS:
            for a in ACC:
                tau, A, inst = cell_data(pol, split, s, a, lg, tr)
                if len(inst) < len(base_inst): out.append(f"  {s:9s} + {a:15s}: MISSING scores ({len(inst)}/{len(base_inst)} instances)"); continue
                r, at, st, per = run(A, tr, tau, inst, TH[f"{pol}|{s}|{a}"]["thr"])
                v = np.array(list(per.values())); rng = np.random.default_rng(0); bs = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(2000)]
                cells[(s, a)] = r
                out.append(f"  {s:9s} + {a:15s}: {100*r:.2f} ({100*(r-first):+.2f} vs first@520) at {at:.2f} attempts, {st:.0f} total steps, rescued {run.rs:.1f} spoiled {run.sp:.1f} "
                           f"(train-fit thr {TH[f'{pol}|{s}|{a}']['thr']:.4g}) [app. CI {100*np.percentile(bs,2.5):+.1f},{100*np.percentile(bs,97.5):+.1f}]")
        best_r = max(("robometer_succ", "robometer_prog"), key=lambda a: TH[f"{pol}|pertaskT|{a}"]["train_succ"])
        if ("verifier", "verifier") in cells and ("pertaskT", best_r) in cells:
            gap = 100 * (cells[("verifier", "verifier")] - cells[("pertaskT", best_r)])
            out.append(f"  KILL-RULE input: verifier+verifier − (pertaskT + {best_r} [best reward on training]) = {gap:+.2f} pts")
    print("\n".join(out)); (V / "crossfit2" / f"grid_{split}.txt").write_text("\n".join(out))


if __name__ == "__main__":
    fit() if sys.argv[1] == "fit" else apply(sys.argv[2])
