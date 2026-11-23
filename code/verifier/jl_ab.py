"""Round-2 key analysis: per-task timer (clock) stopper fixed; fresh 350x3; after the hold. SAME verifier architecture (DINOv2
current-frame head, dense check labels vs labels from success-terminated recordings), plus cross-policy acceptance (the dense head
trained on the OTHER policy judging this policy's clock attempts, with the source policy's threshold).
Categories of a clock attempt (history at the timer stop): (a) never reached success; (b) reached, lost by the stop; (c) holds at the stop,
lost in the hold; (d) holds after the hold (the only one that should be accepted).
Reports (1) attempt-level accept rates and paired decision wins/losses per category, including good (d) attempts wrongly rejected;
(2) order-averaged returned outcomes after the hold, and the changed returned outcomes (instance-orders where the two controllers return
different results), attributed to the category of the first attempt on which the two acceptors' decisions differ."""
import json, sys, itertools
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from jl_wins import head_logits, ORD
from crossfit2 import valid_trace
from crossfit_alt import acc_thr
from grid import logit_table
L3 = json.loads((V / "crossfit2" / "locked_v3.json").read_text()); TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text())
HD = Q / "data/checks/fresh_hold"


def main():
    out = []; P = lambda s: (print(s, flush=True), out.append(s))
    for pol in ("fastwam", "pi05"):
        other = "pi05" if pol == "fastwam" else "fastwam"
        perT = {int(b): int(T) for b, T in L3["addendum"]["pertask_fixed_T"][pol].items()}; frames = sorted(set(perT.values()))
        trt = {(e["task_id"], e["trial"]): valid_trace(e) for e in episodes(pol, "train")}; TRt = {k: v for k, v in trt.items() if v is not None}
        trf = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        hold = {k: json.loads((HD / pol / (f"{k[0]}.json" if k[1] == 0 else f"{k[0]}_t{k[1]}.json")).read_text())["pertask_T"] for k in trf}
        tau = {k: perT[BASE[k[0]]] for k in list(TRt) + list(trf)}
        cat = {k: "d" if hold[k]["success_after_hold"] else "c" if trf[k][tau[k] - 1] else "b" if trf[k][:tau[k]].any() else "a" for k in trf}
        inst = sorted({i for (i, j) in trf if all((i, jj) in trf for jj in range(3))}); it = sorted({i for (i, j) in TRt if all((i, jj) in TRt for jj in range(3))})
        A = {}
        lf = head_logits(pol, "dense", "fresh", frames); A["(a) continued-rollout labels [StayDone]"] = {k: lf[k][tau[k]] > TH[f"{pol}|pertaskT|verifier"]["thr"] for k in trf}
        lo = head_logits(pol, "trunc", "train", frames); lf = head_logits(pol, "trunc", "fresh", frames)
        A["(b) success-terminated recordings"] = {k: lf[k][tau[k]] > acc_thr(lo, TRt, {k: tau[k] for k in TRt}, it) for k in trf}
        lx, _ = logit_table(other, pol, "fresh")      # other policy's 5-fold dense heads on this policy's fresh attempts
        A[f"cross-policy: StayDone trained on {other}"] = {k: lx[k][tau[k]] > TH[f"{other}|pertaskT|verifier"]["thr"] for k in trf}
        n = {c: sum(1 for k in trf if cat[k] == c) for c in "abcd"}
        P(f"\n## [{pol}] clock attempts by history at the timer stop: (a) never reached {n['a']} | (b) reached, lost by the stop {n['b']} | "
          f"(c) holds at the stop, lost in the hold {n['c']} | (d) holds after the hold {n['d']}")
        def run(a):
            rec = {}
            for o in ORD:
                for i in inst:
                    for m, j in enumerate(o):
                        if a[(i, j)] or m == 2: break
                    rec[(o, i)] = (i, j)
            return rec
        R = {nm: run(a) for nm, a in A.items()}
        ref = "(a) continued-rollout labels [StayDone]"
        for nm, a in A.items():
            ret = R[nm]; succ = np.mean([cat[k] == "d" for k in ret.values()])
            ar = " / ".join(f"{np.mean([a[k] for k in trf if cat[k] == c]):.2f}" for c in "abcd")
            P(f"  {nm:44s} success after hold {100*succ:.2f} | accept rate a/b/c/d {ar} | good (d) attempts wrongly rejected {sum(1 for k in trf if cat[k]=='d' and not a[k])}/{n['d']}"
              f" | wrong accepts a/b/c {sum(1 for k in trf if cat[k]=='a' and a[k])}/{sum(1 for k in trf if cat[k]=='b' and a[k])}/{sum(1 for k in trf if cat[k]=='c' and a[k])}")
        for nm in A:
            if nm == ref: continue
            r1, r2, a1, a2 = R[ref], R[nm], A[ref], A[nm]
            dec = " | ".join(f"{c}: StayDone right {sum(1 for k in trf if cat[k]==c and a1[k]==(c=='d') and a2[k]!=(c=='d'))} / other right {sum(1 for k in trf if cat[k]==c and a2[k]==(c=='d') and a1[k]!=(c=='d'))}" for c in "abcd")
            P(f"  decisions, StayDone vs {nm}: {dec}")
            ch = {c: [0.0, 0.0] for c in "abcd"}
            for (o, i), k1 in r1.items():
                k2 = r2[(o, i)]; y1, y2 = cat[k1] == "d", cat[k2] == "d"
                if y1 == y2: continue
                first = next((i, j) for j in o if a1[(i, j)] != a2[(i, j)])
                ch[cat[first]][0 if y1 else 1] += 1 / 6
            P(f"  changed returned outcomes (expected instances of 350; StayDone better / worse), by the first diverging attempt's history: "
              + " | ".join(f"{c}: +{ch[c][0]:.1f} / -{ch[c][1]:.1f}" for c in "abcd")
              + f" | net {sum(v[0]-v[1] for v in ch.values()):+.1f} instances = {100*sum(v[0]-v[1] for v in ch.values())/len(inst):+.2f} pts")
    (V / "crossfit2" / "jl_ab.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
