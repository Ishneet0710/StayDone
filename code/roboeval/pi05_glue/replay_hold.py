"""For each logged episode: replay the first N (normal-limit) actions open-loop from the same seed (checking the logged
success trace for those N steps), then HOLD 100 steps (ee delta 0, last gripper cmd). Writes jsonl, resumable.
usage (sim venv): replay_hold.py --traces DIR --out FILE.jsonl [--shard k --nshard n]"""
import argparse, sys, os, glob, json
from pathlib import Path
import numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/repo/src")
from roboeval_solution.sim import speedups
from roboeval_solution.data.tasks import BUDGET_SECONDS
ap = argparse.ArgumentParser(); ap.add_argument("--traces", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--hold", type=int, default=100)
a = ap.parse_args()
speedups.install_shared_gl(); speedups.install(); speedups.install_lazy_render()
from roboeval.challenge import submission
iface = submission.Interface.from_dict({"action_mode": {"absolute": False, "ee": True}, "control_frequency": 20,
    "observation": {"proprioception": True, "cameras": [{"name": "head", "resolution": [64, 64], "rgb": True, "depth": False}]}})
out = Path(a.out); done = set()
if out.exists(): done = {json.loads(l)["tag"] for l in open(out)}
files = sorted(glob.glob(a.traces + "/*.npz"))[a.shard::a.nshard]
envs = {}
with open(out, "a") as fo:
    for f in files:
        tag = Path(f).stem
        if tag in done: continue
        fam, seed, _ = tag.rsplit("_", 2); seed = int(seed); N = int(round(BUDGET_SECONDS[fam] * 20))
        z = np.load(f); acts, ref = z["actions"], z["succ"]
        r = {"tag": tag, "family": fam, "N": N, "len": len(acts)}
        if len(acts) < N: r["short"] = True; fo.write(json.dumps(r) + "\n"); fo.flush(); continue
        if fam not in envs: envs[fam] = submission.make_env(fam, "PositionAndOrientation", iface)
        env = envs[fam]; speedups.set_render(env, False); env.reset(seed=seed)
        tr = []
        for act in acts[:N]: env.step(act); tr.append(int(bool(env.success)))
        r["exact_N"] = bool(np.array_equal(np.asarray(tr, np.uint8), ref[:N]))
        hold = np.zeros_like(acts[0]); hold[12:14] = acts[N - 1][12:14]
        h = []
        for _ in range(a.hold): env.step(hold); h.append(int(bool(env.success)))
        r["hold"] = "".join(map(str, h)); r["succ_at_N"] = tr[-1]
        fo.write(json.dumps(r) + "\n"); fo.flush()
