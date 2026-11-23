"""R11 "success is a state": on the FRESH test set, attempt 1 (trial 0, 350 instances per policy), for each stopper
  StayDone   = locked verifier STOP (verifier/crossfit2/locked_v2.json rule; deployed logits
               deployed_<pol>_dense_on_<pol>_fresh.json; C=10 checks before 520, k consecutive logits > thr)
  per-task T = locked per-task clock (locked_v2.json addendum.pertask_fixed_T[pol][base])
  fixed 520
replay the logged actions to the stop step s (same env construction as the rollouts; trace checked against the log),
record the success predicate at s, then HOLD 100 env steps (zero motion, gripper at its last command) and record the
predicate at the end of the hold (and whether it ever flipped).
  python fresh_hold.py POLICY SHARD NSHARDS [TRIALS]   (env_plus.sh, QPLAN_CLEAN_PROMPT=1; TRIALS default "0", e.g. "1,2")
Output: data/checks/fresh_hold/<policy>/<task>.json (attempt 1) and <task>_t<k>.json (attempts 2-3); summary via --summary.
Attempts 2-3 (23 Nov): StayDone stop steps from verifier/crossfit2/deployed_dense_fresh_all_<pol>.json (5-fold-mean dense logits
for all 3 attempts, identical to the grid's logit_table; attempt-1 stops reproduce the attempt-1 files exactly). Replays with
identical stop steps for two stoppers are run once and shared (fresh env per replay, so the result is the same).
"""
import json, sys
from pathlib import Path
import numpy as np

Q = Path("/mnt/nas/ishneet/qplan")
OUT = Q / "data/checks/fresh_hold"
C, T0, HOLD = 10, 520, 100
CHECKS = list(range(C, T0, C))
RUNS = {"fastwam": "fastwam_fresh_test", "pi05": "pi05_fresh_test"}


def stop_rule_step(lg, rule):
    sc = np.array([lg[str(t)] for t in CHECKS]); k, thr = rule["k"], rule["thr"]
    if k == 0:
        return T0
    for j in range(len(sc)):
        if j >= k - 1 and sc[j - k + 1:j + 1].min() > thr:
            return CHECKS[j]
    return T0


def load_ep(pol, t, k=0):
    R = Q / "data/rollouts" / RUNS[pol]
    if pol == "fastwam":
        z = np.load(R / "libero_10" / f"task{t}" / f"trial{k:03d}.npz", allow_pickle=True)
        return z["actions_exec"], z["success_trace"]
    z = np.load(R / "ep" / f"task{t}_trial{k}.npz", allow_pickle=True)
    return z["actions"], z["succ_trace"]


def stops(pol, k=0):
    L = json.load(open(Q / "verifier/crossfit2/locked_v2.json"))
    rule = L[pol]["rule"]; perT = L["addendum"]["pertask_fixed_T"][pol]
    S = json.load(open(Q / (f"verifier/crossfit2/deployed_{pol}_dense_on_{pol}_fresh.json" if k == 0 else f"verifier/crossfit2/deployed_dense_fresh_all_{pol}.json")))
    out = {}
    for r in json.load(open(Q / "verifier/fresh_test_insts.json")):
        t = r["task_id"]
        out[t] = {"staydone": stop_rule_step(S[f"{t}_{k}"], rule), "pertask_T": int(perT[str(r["base"])]), "fixed520": T0}
    return out


def summary():
    lines = []
    for pol in ("fastwam", "pi05"):
        rs = [json.load(open(f)) for f in sorted((OUT / pol).glob("*.json"))]
        lines.append(f"[{pol}] n={len(rs)} episodes (fresh set, attempt 1); replay trace mismatches: "
                     f"{sum(not r['replay_matches_log'] for r in rs)}")
        for s in ("staydone", "pertask_T", "fixed520"):
            a = sum(r[s]["success_at_stop"] for r in rs); b = sum(r[s]["success_after_hold"] for r in rs)
            lost = sum(r[s]["success_at_stop"] and not r[s]["success_after_hold"] for r in rs)
            gained = sum((not r[s]["success_at_stop"]) and r[s]["success_after_hold"] for r in rs)
            flick = sum(r[s]["success_at_stop"] and r[s]["success_after_hold"] and r[s]["hold_ever_false"] for r in rs)
            st = np.mean([r[s]["stop"] for r in rs])
            lines.append(f"  {s:10s} success at stop check {a}/{len(rs)} | after 100-step hold {b}/{len(rs)} "
                         f"(lost {lost}, gained {gained}, flickered but ended true {flick}) | mean stop step {st:.0f}")
    txt = "\n".join(lines)
    (Q / "verifier/fresh_hold.txt").write_text(
        "R11 'success is a state': fresh test set attempt 1, replay to the stopper's step, then hold 100 steps "
        "(zero motion, gripper at last command). Script qplan_code/scripts/fresh_hold.py.\n" + txt + "\n")
    print(txt)


def main():
    pol, SH, NS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    trials = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0").split(",")]
    sys.path.insert(0, "/mnt/nas/ishneet/qplan/FastWAM")
    from libero.libero import benchmark
    from experiments.libero.libero_utils import get_libero_env, get_libero_dummy_action
    WAIT, DUMMY = (30, get_libero_dummy_action()) if pol == "fastwam" else (10, [0.0] * 6 + [-1.0])
    od = OUT / pol; od.mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    jobs = [(t, k) for k in trials for t in sorted(stops(pol, k))]
    STk = {k: stops(pol, k) for k in trials}
    for t, k in jobs[SH::NS]:
        ST = STk[k]
        f = od / (f"{t}.json" if k == 0 else f"{t}_t{k}.json")
        if f.exists():
            continue
        acts, tr_log = load_ep(pol, t, k)
        task = suite.get_task(t); init = suite.get_task_init_states(t)[0]
        res = dict(task=t, trial=k, stops=ST[t], replay_matches_log=True); done_s = {}
        for name, s in ST[t].items():
            if s in done_s:
                res[name] = dict(done_s[s]); continue
            # a FRESH env per replay: repeated replays in one env object are not bit-exact (state carried across
            # reset; checked on task 1093: 1st replay matches the log, 2nd/3rd diverge, a new env matches again)
            env, _ = get_libero_env(task, 64, 42)
            if getattr(env, "noise", 0):
                env.noise = 0
            env.reset(); env.set_init_state(init)
            for _ in range(WAIT):
                env.step(DUMMY)
            tr = []
            for a in acts[:s]:
                _, _, done, _ = env.step(np.asarray(a).tolist()); tr.append(bool(done))
            if tr != [bool(x) for x in tr_log[:s]]:
                res["replay_matches_log"] = False
            g = float(np.asarray(acts[s - 1])[-1]); hold = []
            for _ in range(HOLD):
                _, _, done, _ = env.step([0.0] * 6 + [g]); hold.append(bool(done))
            res[name] = dict(stop=s, success_at_stop=bool(tr[-1]), logged_at_stop=bool(tr_log[s - 1]),
                             success_after_hold=bool(hold[-1]), hold_ever_false=bool(not all(hold)),
                             replay_matches_log=tr == [bool(x) for x in tr_log[:s]])
            done_s[s] = res[name]
            env.close()
        json.dump(res, open(f, "w"))
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    summary() if sys.argv[1] == "--summary" else main()
