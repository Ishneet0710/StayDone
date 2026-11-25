"""Frame- and class-matched control (pre-declared 25 Nov, amendment ~01:00 UTC). Four training sets per policy with, per base task,
exactly the cut set's positive / negative counts, subsampled without replacement from the same 1,059 training rollouts:
 1 cut at first success (P1 = all first-success frames; N3), 2 continued truncated at first loss of success (P2; N3),
 3 continued, post-undo negatives replaced by pre-success negatives (P4; N3), 4 full continued (P4; N4).
Same task-ID head / DINOv2 features / 5 instance folds / 30 epochs over the same sample count / 5-head mean / grid-objective acceptor
threshold on OOF scores at the per-task timer. Evaluated on the test set after the hold at the timer.
usage: CUDA_VISIBLE_DEVICES=g python matched_frames.py POLICY  -> crossfit2/matched_frames_<pol>.txt"""
import json, sys, itertools
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
import crossfit2 as CF
from grid import logit_table, stop_time
from crossfit_alt import acc_thr
from jl_wins import head_logits
ORD = list(itertools.permutations(range(3))); FOLDS = CF.FOLDS; HD = Q / "data/checks/fresh_hold"
L3 = json.loads((V / "crossfit2" / "locked_v3.json").read_text()); TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text())
CHK = list(range(0, 700, 10)) + [699]


@torch.no_grad()
def logits(ms, pol, split, oof, FR):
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


def pools(d):
    """frame categories of one rollout (labels from the validated per-step trace)."""
    tr = d["tr"]; s = d["e"]["first_success_step"] if d["e"]["success_once"] else None
    fr = sorted(set(t for t in CHK if t in d["pos"]) | ({s} if s else set()))
    lab = {t: (0.0 if t == 0 else float(tr[t - 1])) for t in fr}
    if s is None: return dict(pre=fr, undo=[], first=[], run=[], later=[])
    loss = next((t for t in fr if t > s and lab[t] == 0), 10**9)
    return dict(pre=[t for t in fr if t < s], undo=[t for t in fr if t > s and lab[t] == 0], first=[s],
                run=[t for t in fr if s < t < loss and lab[t] == 1], later=[t for t in fr if t > loss and lab[t] == 1])


def build(D, rng):
    """returns {row: {key: (frames, labels)}}, counts"""
    sel = {r: {d["key"]: [] for d in D} for r in (1, 2, 3, 4)}; cnt = {}
    for b in range(10):
        Db = [d for d in D if d["e"]["base"] == b]; P = {d["key"]: pools(d) for d in Db}
        n_pos = int(sum(d["tY"].sum() for d in Db)); n_neg = int(sum((d["tY"] == 0).sum() for d in Db))
        U = lambda cats: [(d["key"], t) for d in Db for c in cats for t in P[d["key"]][c]]
        pick = lambda L, n: [L[i] for i in rng.choice(len(L), n, replace=False)]
        P1 = U(["first"]); assert len(P1) == n_pos
        P2 = pick(U(["first", "run"]), n_pos); P4 = pick(U(["first", "run", "later"]), n_pos)
        N4 = pick(U(["pre", "undo"]), n_neg); undo = set(U(["undo"])); keep = [x for x in N4 if x not in undo]
        rest = [x for x in U(["pre"]) if x not in set(keep)]; N3 = keep + pick(rest, n_neg - len(keep))
        for r, (Ps, Ns) in {1: (P1, N3), 2: (P2, N3), 3: (P4, N3), 4: (P4, N4)}.items():
            for k, t in Ps: sel[r][k].append((t, 1.0))
            for k, t in Ns: sel[r][k].append((t, 0.0))
        cnt[b] = dict(pos=n_pos, neg=n_neg, undo_in_N4=len(N4) - len(keep), pos_pool={"P2": len(U(["first", "run"])), "P4": len(U(["first", "run", "later"]))})
    return sel, cnt


def main():
    pol = sys.argv[1]; out = []; P = lambda s: (print(s, flush=True), out.append(s))
    D = CF.load(pol, "train", need_train=True); rng = np.random.default_rng(20261125)
    sel, cnt = build(D, rng)
    trt = {d["key"]: d["tr"] for d in D}; it = sorted({i for (i, j) in trt if all((i, jj) in trt for jj in range(3))})
    perT = {int(b): int(T) for b, T in L3["addendum"]["pertask_fixed_T"][pol].items()}; FR = sorted(set(perT.values()))
    trf = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
    hold = {k: json.loads((HD / pol / (f"{k[0]}.json" if k[1] == 0 else f"{k[0]}_t{k[1]}.json")).read_text()) for k in trf}
    inst = sorted({i for (i, j) in trf if all((i, jj) in trf for jj in range(3))})
    taut = {k: perT[BASE[k[0]]] for k in trt}; tauf = {k: perT[BASE[k[0]]] for k in trf}
    Yh = {k: hold[k]["pertask_T"]["success_after_hold"] for k in trf}; assert all(hold[k]["pertask_T"]["stop"] == tauf[k] for k in trf)
    cat = {k: "d" if Yh[k] else "c" if trf[k][tauf[k] - 1] else "b" if trf[k][:tauf[k]].any() else "a" for k in trf}
    P(f"## [{pol}] matched rows at the per-task timer; test {len(inst)}x3, success after hold; history counts never/lost-by-stop/lost-in-hold/holds "
      + " / ".join(str(sum(1 for k in trf if cat[k] == c)) for c in "abcd"))
    P(f"  per-task counts (pos, neg, post-undo negatives in N4): " + "; ".join(f"b{b} {c['pos']}/{c['neg']}/{c['undo_in_N4']}" for b, c in cnt.items()))
    tot_p = sum(c["pos"] for c in cnt.values()); tot_n = sum(c["neg"] for c in cnt.values())
    acc = {}
    for r in (1, 2, 3, 4):
        for d in D:
            fl = sel[r][d["key"]]
            d["tX"] = d["F"][[d["pos"][t] for t, _ in fl]] if fl else None; d["tY"] = np.array([y for _, y in fl], np.float32)
        ns = [len(sel[r][d["key"]]) for d in D]; assert sum(ns) == tot_p + tot_n
        ms = [CF.train([d for d in D if FOLDS[str(d["key"][0])] != f], "trunc")[0] for f in range(5)]
        oof = logits(ms, pol, "train", True, FR); dep = logits(ms, pol, "fresh", False, FR)
        thr = acc_thr(oof, trt, taut, it); acc[f"row {r}"] = {k: dep[k][tauf[k]] > thr for k in trf}
        torch.save([m.state_dict() for m in ms], V / "models" / f"matched_{pol}_row{r}.pt")
    cutlo = head_logits(pol, "trunc", "train", FR); cutlf = head_logits(pol, "trunc", "fresh", FR)
    lgf = {tuple(map(int, k.split("_"))): {int(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
    acc["original cut"] = {k: cutlf[k][tauf[k]] > acc_thr(cutlo, trt, taut, it) for k in trf}
    acc["original full continued"] = {k: lgf[k][tauf[k]] > TH[f"{pol}|pertaskT|verifier"]["thr"] for k in trf}
    names = {"row 1": "1 cut at first success (matched)", "row 2": "2 continued, truncated at first loss", "row 3": "3 continued, undo negs -> pre-success",
             "row 4": "4 full continued (matched)", "original cut": "original cut (unmatched)", "original full continued": "original full continued (unmatched)"}
    res = {}
    for nm, A in acc.items():
        rec = run(A, tauf, inst); s_ = 100 * np.mean([Yh[k] for k, _, _ in rec]); res[nm] = s_
        kr = {c: np.mean([A[k] for k in trf if cat[k] == c]) for c in "abcd"}
        pn = f"{tot_p}/{tot_n}" if nm.startswith("row") else "-"
        P(f"  {names[nm]:40s}: after hold {s_:6.2f} | keep lost-by-stop {kr['b']:.2f} | keep holds {kr['d']:.2f} | keep never {kr['a']:.2f} | keep lost-in-hold {kr['c']:.2f} | att {np.mean([a for _, a, _ in rec]):.2f} | pos/neg {pn}")
    g = res["original full continued"] - res["original cut"]
    P(f"  recovery of the cut->continued gap ({g:+.2f}): " + ", ".join(f"row {r} {(res[f'row {r}'] - res['original cut']) / g:+.2f}" for r in (1, 2, 3, 4)))
    (V / "crossfit2" / f"matched_frames_{pol}.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
