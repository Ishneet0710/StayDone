"""(a) settled-positive control: train the StayDone recipe on CUT labels (success-terminated: pre-success negatives + the first-success
frame positive; never-successful rollouts negative) PLUS settled hold frames (replayed to first success, held still 100 steps; frames every
10 hold steps labelled by the success flag) -> 'cut+hold'. Same DINOv2 features, folds, 30-epoch recipe as crossfit2. Thresholds:
timer acceptor and StayDone-stop acceptor fit on OOF training scores with the grid objective. Evaluate on fresh 350x3 after the hold,
next to continued labels and cut labels; accept rates by timer-attempt history; class balance of the three label sets."""
import json, sys, itertools
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
import crossfit2 as CF
from train_head import Head
from grid import logit_table, stop_time
from crossfit_alt import acc_thr
from jl_wins import head_logits
ORD = list(itertools.permutations(range(3)))
MODE = sys.argv[1] if len(sys.argv) > 1 else "pos"   # pos = pre-declared (all hold frames positive); flag = hold frames labelled by the success flag
FOLDS = CF.FOLDS; FR = CF.CHECKS + [520]; HD = Q / "data/checks/fresh_hold"
L3 = json.loads((V / "crossfit2" / "locked_v3.json").read_text()); TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text())


@torch.no_grad()
def logits(ms, pol, split, oof):
    out = {}
    for e in episodes(pol, split):
        z = np.load(V / "feats" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz"); pos = {int(i): k for k, i in enumerate(z["idx"])}
        x = torch.tensor(z["feat"][[pos[t] for t in FR]]).cuda(); b = torch.full((len(FR),), e["base"]).cuda()
        lg = ms[FOLDS[str(e["task_id"])]](x, b) if oof else torch.stack([m(x, b) for m in ms]).mean(0)
        out[(e["task_id"], e["trial"])] = dict(zip(FR, lg.cpu().numpy().tolist()))
    return out


def run(A, tau, inst):
    rec = []
    for o in ORD:
        for i in inst:
            for n, j in enumerate(o):
                if A[(i, j)] or n == 2: break
            rec.append(((i, j), n + 1, sum(tau[(i, jj)] for jj in o[:n + 1])))
    return rec


def main():
    out = []; P = lambda s: (print(s, flush=True), out.append(s))
    for pol in ("fastwam", "pi05"):
        D = CF.load(pol, "train", need_train=True); nh = nhp = nflip = 0
        for d in D:
            f = V / "feats_hold" / pol / f"task{d['key'][0]}_trial{d['key'][1]}.npz"
            d["hX"], d["hY"] = d["tX"], d["tY"]
            if f.exists():
                z = np.load(f); d["hX"] = np.concatenate([d["tX"], z["feat"]]) if d["tX"] is not None else z["feat"]
                yh = np.ones_like(z["y"]) if MODE == "pos" else z["y"]
                d["hY"] = np.concatenate([d["tY"], yh]); nh += 1; nhp += int(z["y"].sum()) if MODE == "flag" else len(z["y"]); nflip += int((z["y"] == 0).sum())
        # class balance
        bal = {}
        for nm, kx, ky in (("continued (dense)", "dX", "dY"), ("cut (success-terminated)", "tX", "tY"), ("cut + settled hold", "hX", "hY")):
            ys = [d[ky] for d in D if d.get(ky) is not None]; pos = sum(float(y.sum()) for y in ys); tot = sum(len(y) for y in ys)
            succ = [d for d in D if d["e"]["success_once"]]
            bal[nm] = f"{pos/len(D):.2f} positives / rollout ({pos/max(len(succ),1):.2f} per successful rollout), positive fraction {pos/tot:.3f}, {tot/len(D):.1f} samples / rollout"
        P(f"\n## [{pol}] settled-hold replays used: {nh} successful training rollouts, {nhp} positive hold frames ({nflip} hold frames where the flag had flipped; label mode {MODE})")
        for nm, s in bal.items(): P(f"  class balance {nm:26s}: {s}")
        for d in D: d["tX_orig"], d["tY_orig"] = d["tX"], d["tY"]; d["tX"], d["tY"] = d["hX"], d["hY"]
        ms = []
        for f in range(5):
            m, n, pr = CF.train([d for d in D if FOLDS[str(d["key"][0])] != f], "trunc"); ms.append(m)
        oof = logits(ms, pol, "train", True); dep = logits(ms, pol, "fresh", False)
        trt = {d["key"]: d["tr"] for d in D if d["tr"] is not None}; it = sorted({i for (i, j) in trt if all((i, jj) in trt for jj in range(3))})
        lgt, _ = logit_table(pol, pol, "train")
        lgf = {tuple(map(int, k.split("_"))): {int(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
        trf = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        hold = {k: json.loads((HD / pol / (f"{k[0]}.json" if k[1] == 0 else f"{k[0]}_t{k[1]}.json")).read_text()) for k in trf}
        inst = sorted({i for (i, j) in trf if all((i, jj) in trf for jj in range(3))})
        perT = {int(b): int(T) for b, T in L3["addendum"]["pertask_fixed_T"][pol].items()}; frames = sorted(set(perT.values()))
        cutlo = head_logits(pol, "trunc", "train", frames); cutlf = head_logits(pol, "trunc", "fresh", frames)
        for stop in ("pertaskT", "verifier"):
            taut = {k: stop_time(pol, stop, k, lgt) for k in trt}; tauf = {k: stop_time(pol, stop, k, lgf) for k in trf}
            name = {"pertaskT": "timer", "verifier": "StayDone stop"}[stop]; hn = {"pertaskT": "pertask_T", "verifier": "staydone"}[stop]
            Yh = {k: hold[k][hn]["success_after_hold"] for k in trf}
            cat = {k: "d" if Yh[k] else "c" if trf[k][tauf[k] - 1] else "b" if trf[k][:tauf[k]].any() else "a" for k in trf}
            thr = acc_thr(oof, trt, taut, it)
            acc = {"cut + settled hold (new)": {k: dep[k][tauf[k]] > thr for k in trf},
                   "continued labels (StayDone)": {k: lgf[k][tauf[k]] > TH[f"{pol}|{stop}|verifier"]["thr"] for k in trf}}
            if stop == "pertaskT":
                acc["cut labels"] = {k: cutlf[k][tauf[k]] > acc_thr(cutlo, trt, taut, it) for k in trf}
            for nm, A in acc.items():
                rec = run(A, tauf, inst); s_ = np.mean([Yh[k] for k, _, _ in rec])
                ar = " / ".join(f"{np.mean([A[k] for k in trf if cat[k] == c]):.2f}" for c in "abcd")
                P(f"  [{name:13s}] {nm:30s}: after hold {100*s_:.2f} | att {np.mean([a for _, a, _ in rec]):.2f} | steps {np.mean([s for _, _, s in rec]):.0f} | accept rate never/lost-by-stop/lost-in-hold/holds {ar}"
                  f" | good rejected {sum(1 for k in trf if cat[k]=='d' and not A[k])}/{sum(1 for k in trf if cat[k]=='d')}")
            P(f"  [{name}] history counts never/lost-by-stop/lost-in-hold/holds: " + " / ".join(str(sum(1 for k in trf if cat[k] == c)) for c in "abcd"))
    (V / "crossfit2" / f"settle_{MODE}.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
