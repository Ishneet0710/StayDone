"""Per logged attempt: (1) persistent success: stop at the normal limit N, freeze 100; (2) fork at s* = first step where
success has held 10 consecutive steps: branch B = replay to s*, freeze 100. Also checks the logged trace for exactness.
An optional fixed timer replays the check used by the matched verifier experiment instead.
usage: replay_all.py --traces DIR --out FILE.jsonl [--shard k --nshard n]"""
import argparse, sys, glob, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/glue")
import replay_lib as RL
from roboeval_solution.data.tasks import BUDGET_SECONDS
ap = argparse.ArgumentParser(); ap.add_argument("--traces", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--timer", type=int)
ap.add_argument("--episodes", type=Path)
a = ap.parse_args()
if (a.timer is None) != (a.episodes is None):
    ap.error("--timer and --episodes are required together")
terminations = {}
if a.episodes is not None:
    for line in a.episodes.read_text().splitlines():
        episode = json.loads(line)
        if "cont" in episode:
            terminations[episode["cont"]["tag"]] = episode["termination"]
get = RL.make_envs_factory()
out = Path(a.out); done = set()
if out.exists(): done = {json.loads(l)["tag"] for l in open(out)}
def stop_step(s, k=10):
    c = 0
    for i, x in enumerate(s):
        c = c + 1 if x else 0
        if c >= k: return i + 1
    return None
with open(out, "a") as fo:
    for f in sorted(glob.glob(a.traces + "/*.npz"))[a.shard::a.nshard]:
        tag = Path(f).stem
        if tag in done: continue
        fam, seed, _ = tag.rsplit("_", 2); N = int(round(BUDGET_SECONDS[fam] * 20))
        with np.load(f, allow_pickle=False) as z:
            acts, ref = z["actions"], z["succ"]
        r = {"tag": tag, "family": fam, "N": N, "len": len(acts)}
        env = get(fam)
        if a.timer is not None:
            if a.timer < 1 or a.timer > N or a.timer % 10:
                raise ValueError(f"Timer {a.timer} is outside the recorded ten-step grid for {fam}")
            forced = terminations[tag] in {"fail", "unhealthy", "error"} and len(acts) <= a.timer
            r.update(timer=a.timer, forced_failure=forced)
            if forced:
                r.update(timer_exact=None, goal_after_hold=False, history="forced_failure")
            else:
                if len(acts) < a.timer:
                    raise ValueError(f"{tag} ended before the timer with termination {terminations[tag]}")
                result = RL.stop_hold(env, seed, acts, a.timer)
                r.update(timer_exact=bool(np.array_equal(result.pop("prefix_trace"), ref[:a.timer])),
                         goal_after_hold=result["end"], hold=result)
                if result["end"]:
                    r["history"] = "holds"
                elif ref[a.timer - 1]:
                    r["history"] = "lost_in_hold"
                elif ref[:a.timer].any():
                    r["history"] = "lost_by_stop"
                else:
                    r["history"] = "never_reached"
            fo.write(json.dumps(r) + "\n"); fo.flush()
            continue
        if len(acts) >= N:
            q = RL.stop_hold(env, seed, acts, N)
            r["N_exact"] = bool(np.array_equal(q.pop("prefix_trace"), ref[:N])); r["persist"] = q
        S = stop_step(ref)
        r["S"] = S
        if S is not None:
            q = RL.stop_hold(env, seed, acts, S)
            r["fork_exact"] = bool(np.array_equal(q.pop("prefix_trace"), ref[:S])); r["forkB"] = q
        fo.write(json.dumps(r) + "\n"); fo.flush()
