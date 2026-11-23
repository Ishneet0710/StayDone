"""After-hold STOP+ACCEPT on the fresh 350 x 3 set (pre-declared 23 Nov ~11:00 UTC; no re-tuning).
Acceptance is decided at the stop check with the locked grid thresholds (crossfit2/grid_thresholds.json); the accepted (or forced
final) attempt's outcome is scored (a) at the stop check (as in the grid) and (b) after a 100-step zero-motion hold
(data/checks/fresh_hold/<pol>/<task>[_t<k>].json, fresh env per replay). Order-averaged over the 6 attempt orders; counts are out of
6 x 350 = 2100 instance-orders. Steps = env steps to the accepted stop summed over attempts, EXCLUDING the single 100-step hold
(+100 if the hold is counted). Paired instance bootstrap (2,000) for after-hold Delta vs clock + Robometer."""
import json, sys, itertools
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from grid import stop_time, rbm
ORD = list(itertools.permutations(range(3)))
TH = json.loads((V / "crossfit2" / "grid_thresholds.json").read_text())
HD = Q / "data/checks/fresh_hold"
SNAME = {"verifier": "staydone", "pertaskT": "pertask_T", "fixed520": "fixed520"}
RBM = {"fastwam": "robometer_prog", "pi05": "robometer_succ"}     # best training-side reward acceptor under the per-task clock (kill rule)


def main():
    out = []; P = lambda s: (print(s, flush=True), out.append(s))
    for pol in ("fastwam", "pi05"):
        lg = {tuple(map(int, k.split("_"))): {int(t): v for t, v in d.items()} for k, d in json.loads((V / "crossfit2" / f"deployed_dense_fresh_all_{pol}.json").read_text()).items()}
        tr = {(e["task_id"], e["trial"]): trace(e) for e in episodes(pol, "fresh")}
        hold, mism = {}, 0
        for (t, k) in tr:
            f = HD / pol / (f"{t}.json" if k == 0 else f"{t}_t{k}.json")
            if f.exists():
                h = json.loads(f.read_text()); hold[(t, k)] = h; mism += not h["replay_matches_log"]
        inst = sorted({t for (t, k) in tr if all((t, j) in hold for j in range(3))})
        P(f"\n## [{pol}] fresh {len(inst)} instances x 3 attempts (hold files {len(hold)}; replay-trace mismatches {mism}); Robometer readout = {RBM[pol]}")
        combos = [("verifier", "verifier"), ("pertaskT", RBM[pol]), ("pertaskT", "verifier"), ("verifier", RBM[pol]), ("fixed520", "verifier"), ("fixed520", "blind")]
        R = {}
        for s, a in combos:
            thr = TH[f"{pol}|{s}|{a}"]["thr"]; cnt_s = cnt_h = 0; att = steps = 0; per = {}
            for o in ORD:
                for i in inst:
                    st = 0
                    for n, j in enumerate(o):
                        key = (i, j); tau = stop_time(pol, s, key, lg); st += tau
                        if a == "blind": sc = np.inf
                        elif a == "verifier": sc = lg[key][tau]
                        else: sc = rbm(pol, "fresh", key, tau, "prog_last" if a == "robometer_prog" else "succ_last")
                        if sc > thr or n == 2: break
                    hk = hold[key][SNAME[s]]; assert hk["stop"] == tau, (key, s, hk["stop"], tau)
                    ys, yh = bool(tr[key][tau - 1]), bool(hk["success_after_hold"])
                    cnt_s += ys; cnt_h += yh; att += n + 1; steps += st
                    p = per.setdefault(i, [0.0, 0.0]); p[0] += ys / 6; p[1] += yh / 6
            N = 6 * len(inst); R[(s, a)] = dict(cs=cnt_s, ch=cnt_h, N=N, att=att / N, steps=steps / N, per=per)
        ref = R[("pertaskT", RBM[pol])]; one = R[("fixed520", "blind")]
        for (s, a), r in R.items():
            name = {("verifier", "verifier"): "StayDone stop + StayDone accept", ("pertaskT", RBM[pol]): f"clock + Robometer ({RBM[pol][10:]}) accept",
                    ("pertaskT", "verifier"): "clock + StayDone accept", ("verifier", RBM[pol]): f"StayDone stop + Robometer ({RBM[pol][10:]}) accept",
                    ("fixed520", "verifier"): "fixed 520 + StayDone accept", ("fixed520", "blind"): "one attempt to 520 (+hold)"}[(s, a)]
            v = np.array([r["per"][i][1] - ref["per"][i][1] for i in inst]); rng = np.random.default_rng(0)
            bs = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(2000)]
            P(f"  {name:38s}: at stop {r['cs']}/{r['N']} = {100*r['cs']/r['N']:.3f} | after hold {r['ch']}/{r['N']} = {100*r['ch']/r['N']:.3f} | "
              f"Δ vs clock+Rbm at stop {100*(r['cs']-ref['cs'])/r['N']:+.3f}, after hold {100*(r['ch']-ref['ch'])/r['N']:+.3f} "
              f"[after-hold paired CI {100*np.percentile(bs,2.5):+.2f},{100*np.percentile(bs,97.5):+.2f}] | Δ vs one attempt at stop {100*(r['cs']-one['cs'])/r['N']:+.3f}, "
              f"after hold {100*(r['ch']-one['ch'])/r['N']:+.3f} | attempts {r['att']:.3f} | steps {r['steps']:.1f} excl. hold ({r['steps']+100:.1f} incl.)")
    (V / "crossfit2" / "hold_joint.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
