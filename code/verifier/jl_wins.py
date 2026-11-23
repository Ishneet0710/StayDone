"""Jiafei-level review, analysis 1: where the ACCEPT wins come from (clock stopper, fresh 350x3, after the 100-step hold).
Category of each clock attempt (stop at the locked per-task T): (a) never reached success by the stop; (b) reached success, already
undone at the stop; (c) successful at the stop, lost during the hold; (d) successful after the hold. The correct accept decision is
'accept' only in (d). Decision-level paired wins/losses of StayDone ACCEPT vs each other acceptor per category, plus the order-averaged
clock+acceptor success after the hold. Heads with other labels (success-terminated, endpoint, sparse 'main') use their crossfit2 fold
heads (same DINOv2 features/architecture), OOF logits at the clock step for the threshold (grid objective), 5-head mean on fresh."""
import json, sys, itertools
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from train_head import Head
from grid import rbm, logit_table
from crossfit2 import valid_trace
from crossfit_alt import acc_thr
from after_hold_grid import lm_acceptor
torch.set_num_threads(8)
ORD = list(itertools.permutations(range(3)))
TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text()); L3 = json.loads((V / "crossfit2" / "locked_v3.json").read_text())
FOLDS = json.loads((V / "crossfit" / "folds.json").read_text()); HD = Q / "data/checks/fresh_hold"
RBM = {"fastwam": "prog_last", "pi05": "succ_last"}; RK = {"fastwam": "robometer_prog", "pi05": "robometer_succ"}


@torch.no_grad()
def head_logits(pol, cand, split, frames):
    ms = []
    for f in range(5):
        m = Head(); m.load_state_dict(torch.load(V / "models" / f"cf2_{pol}_{cand}_fold{f}.pt", map_location="cpu")["state"]); ms.append(m.eval())
    out = {}
    for e in episodes(pol, split):
        fp = V / "feats" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npz"; z = np.load(fp); pos = {int(i): k for k, i in enumerate(z["idx"])}
        x = torch.tensor(z["feat"][[pos[t] for t in frames]]); b = torch.full((len(frames),), e["base"])
        lg = ms[FOLDS[str(e["task_id"])]](x, b).numpy() if split == "train" else torch.stack([m(x, b) for m in ms]).mean(0).numpy()
        out[(e["task_id"], e["trial"])] = dict(zip(frames, lg.tolist()))
    return out


def main():
    out = []; P = lambda s: (print(s, flush=True), out.append(s))
    for pol in ("fastwam", "pi05"):
        perT = {int(b): int(T) for b, T in L3["addendum"]["pertask_fixed_T"][pol].items()}
        frames = sorted(set(perT.values()))
        trt = {(e["task_id"], e["trial"]): valid_trace(e) for e in episodes(pol, "train")}
        trf = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        hold = {k: json.loads((HD / pol / (f"{k[0]}.json" if k[1] == 0 else f"{k[0]}_t{k[1]}.json")).read_text())["pertask_T"] for k in trf}
        tau = {k: perT[BASE[k[0]]] for k in list(trt) + list(trf)}
        cat = {}
        for k in trf:
            t, tr = tau[k], trf[k]
            cat[k] = "d" if hold[k]["success_after_hold"] else "c" if tr[t - 1] else "b" if tr[:t].any() else "a"
        inst = sorted({i for (i, j) in trf if all((i, jj) in trf for jj in range(3))}); TRt = {k: v for k, v in trt.items() if v is not None}
        it = sorted({i for (i, j) in TRt if all((i, jj) in TRt for jj in range(3))})
        A = {}
        for cand, nm in (("dense", "StayDone (dense continued labels)"), ("trunc", "success-terminated labels"), ("endpoint", "endpoint labels"), ("main", "sparse continued labels")):
            lo = head_logits(pol, cand, "train", frames); lf = head_logits(pol, cand, "fresh", frames)
            thr = TH[f"{pol}|pertaskT|verifier"]["thr"] if cand == "dense" else acc_thr(lo, TRt, {k: tau[k] for k in TRt}, it)
            A[nm] = {k: lf[k][tau[k]] > thr for k in trf}
        A["zero-shot Robometer"] = {k: rbm(pol, "fresh", k, tau[k], RBM[pol]) > TH[f"{pol}|pertaskT|{RK[pol]}"]["thr"] for k in trf}
        lgt, trt2 = logit_table(pol, pol, "train")
        lgf = {tuple(map(int, k.split("_"))): {int(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
        A["label-matched Robometer"], _ = lm_acceptor(pol, "pertaskT", lgt, trt2, lgf, trf)
        cnt = {c: sum(1 for k in trf if cat[k] == c) for c in "abcd"}
        P(f"\n## [{pol}] clock attempts (1050) by category: (a) never reached {cnt['a']}, (b) reached but undone at the stop {cnt['b']}, "
          f"(c) successful at stop, lost in hold {cnt['c']}, (d) successful after hold {cnt['d']}")
        ref = A["StayDone (dense continued labels)"]
        for nm, a in A.items():
            acc_rate = {c: np.mean([a[k] for k in trf if cat[k] == c]) for c in "abcd"}
            ys = []
            for o in ORD:
                for i in inst:
                    for n, j in enumerate(o):
                        if a[(i, j)] or n == 2: break
                    ys.append(cat[(i, j)] == "d")
            line = f"  {nm:36s} clock+accept after hold {100*np.mean(ys):.2f} | accept rate a/b/c/d {acc_rate['a']:.2f}/{acc_rate['b']:.2f}/{acc_rate['c']:.2f}/{acc_rate['d']:.2f}"
            if a is not ref:
                wl = []
                for c in "abcd":
                    right = lambda acc: acc == (c == "d")
                    w = sum(1 for k in trf if cat[k] == c and right(ref[k]) and not right(a[k])); l_ = sum(1 for k in trf if cat[k] == c and not right(ref[k]) and right(a[k]))
                    wl.append(f"{c}: +{w}/-{l_}")
                line += " | StayDone decision wins/losses vs this: " + ", ".join(wl)
            P(line)
    (V / "crossfit2" / "jl_wins.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
