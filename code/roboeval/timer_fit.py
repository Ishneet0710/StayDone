"""Per-task timer (locked protocol sec. 5): T in {10,...,N} maximising mean training-pool persistent success, where a rollout counts as a
success at T iff the predicate holds at T AND at the end of the 100-step freeze (replay). pred(T) is an exact upper bound, so ticks are
evaluated in decreasing-bound order (3 per task per round) until no unevaluated tick can reach the best exact value; ties -> larger T.
usage: python timer_fit.py POLICY NWORKERS   -> sd/timers_<pol>.json, sd/timer_table_<pol>.json, replays in sd/replays/train_<pol>_*.jsonl"""
import sys, json, glob, subprocess, time
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/sd")
from re_common import *
pol, W = sys.argv[1], int(sys.argv[2])
E = episodes(pol, "train") + episodes(pol, "val")
print(pol, "training pool", len(E), flush=True)
ENV = {"pi05": ". /mnt/nas/ishneet/qplan/roboeval/env.sh; cd /mnt/nas/ishneet/qplan/roboeval/repo; export CUDA_VISIBLE_DEVICES=; PY=.venv-sim/bin/python",
       "rho": ". /mnt/nas/ishneet/qplan/roboeval/rho/env.sh; source $RHO/venvs/rho/bin/activate; export RHO_ENVDIR=$RHO/src/rhobotics/environments/roboeval "
              "PYTHONPATH=$RHO/glue:$RHO/src/rhobotics/environments/roboeval CUDA_VISIBLE_DEVICES=; PY=python"}[pol]


def load_rep():
    out = {}
    for f in glob.glob(str(SD / "replays" / f"train_{pol}_*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if "error" not in r: out[(r["split"], r["tag"], r["S"])] = r
    return out


def run_jobs(jobs, rnd):
    jf = SD / "replays" / f"jobs_train_{pol}_r{rnd}.json"; json.dump(jobs, open(jf, "w"))
    ps = [subprocess.Popen(["bash", "-c", f"{ENV}; $PY {SD}/replay_jobs.py {pol} {jf} {SD}/replays/train_{pol}_r{rnd}_s{k}.jsonl {k} {W} "
                                         f"> {SD}/logs/timer_{pol}_r{rnd}_s{k}.log 2>&1"]) for k in range(W)]
    for p in ps: p.wait()


rnd = 0
while True:
    rep = load_rep(); jobs = []; done = {}
    for k in range(8):
        Ek = [e for e in E if e["task"] == k]; N = Ek[0]["N"]; ticks = list(range(10, N + 1, 10))
        ub = {T: np.mean([pred(e, T) for e in Ek]) for T in ticks}
        exact = {}
        for T in ticks:
            need = [e for e in Ek if pred(e, T)]
            if all((e["split"], e["tag"], T) in rep for e in need):
                exact[T] = np.mean([bool(pred(e, T)) and rep[(e["split"], e["tag"], T)]["pred_at_stop"] and rep[(e["split"], e["tag"], T)]["end"]
                                    if pred(e, T) else 0 for e in Ek])
        best = max(exact.values()) if exact else -1
        cand = sorted([T for T in ticks if T not in exact and ub[T] >= best - 1e-12], key=lambda T: (-ub[T], -T))
        if not cand:
            Tb = max([T for T in exact if abs(exact[T] - best) < 1e-12])
            done[k] = dict(family=Ek[0]["fam"], N=N, T=Tb, persistent=best, ub_at_T=ub[Tb], n=len(Ek), evaluated=sorted(exact), exact={str(T): v for T, v in exact.items()})
            continue
        for T in cand[:3]:
            jobs += [dict(split=e["split"], tag=e["tag"], S=T) for e in Ek if pred(e, T) and (e["split"], e["tag"], T) not in rep]
    print(f"round {rnd}: tasks done {len(done)}/8, replays {len(jobs)}", flush=True)
    if len(done) == 8: break
    t0 = time.time(); run_jobs(jobs, rnd); print(f"  round {rnd} took {time.time()-t0:.0f}s", flush=True); rnd += 1
rep = load_rep()
json.dump({CFG[pol]["fams"][k]: v["T"] for k, v in done.items()}, open(SD / f"timers_{pol}.json", "w"), indent=1)
json.dump({str(k): v for k, v in done.items()}, open(SD / f"timer_table_{pol}.json", "w"), indent=1)
mis = sum(not r["exact"] for r in rep.values())
print("timers", {v["family"]: (v["T"], round(v["persistent"], 3)) for v in done.values()}, "replays", len(rep), "mismatches", mis, flush=True)
