"""Replay logged executed actions open-loop in RoboEval from the same seed; compare per-step success trace.
usage (sim venv): replay_trace.py --traces DIR [--tags tag,tag|--n N] [--hold-at S --hold-steps 100]
 --hold-at: replay the first S logged actions, then hold (ee delta 0, last gripper cmd) HOLD steps; prints end success.
"""
import argparse, sys, os, glob, json
from pathlib import Path
import numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/repo/src")
from roboeval_solution.sim import speedups
from roboeval_solution.data.tasks import split_variation_name

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True); ap.add_argument("--tags", default=""); ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--hold-at", type=int, default=0); ap.add_argument("--hold-steps", type=int, default=100)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    speedups.install_shared_gl(); speedups.install(); speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface = submission.Interface.from_dict({"action_mode": {"absolute": False, "ee": True}, "control_frequency": 20,
        "observation": {"proprioception": True, "cameras": [{"name": "head", "resolution": [64, 64], "rgb": True, "depth": False}]}})
    files = sorted(glob.glob(a.traces + "/*.npz"))
    if a.tags: files = [f for f in files if Path(f).stem in a.tags.split(",")]
    files = files[: a.n] if not a.tags else files
    envs, res = {}, []
    for f in files:
        tag = Path(f).stem; fam, seed, _ = tag.rsplit("_", 2); seed = int(seed)
        z = np.load(f); acts, ref = z["actions"], z["succ"]
        if fam not in envs: envs[fam] = submission.make_env(fam, "PositionAndOrientation", iface)
        env = envs[fam]
        speedups.set_render(env, False)
        env.reset(seed=seed)
        tr = []
        for t, act in enumerate(acts):
            env.step(act); tr.append(int(bool(env.success)))
        tr = np.asarray(tr, np.uint8)
        r = {"tag": tag, "len": len(acts), "exact": bool(np.array_equal(tr, ref)), "n_mismatch": int((tr != ref).sum()),
             "first_mismatch": int(np.argmax(tr != ref)) if (tr != ref).any() else -1}
        if a.hold_at:
            speedups.set_render(env, False); env.reset(seed=seed)
            for act in acts[: a.hold_at]: env.step(act)
            hold = np.zeros_like(acts[0]); hold[12:14] = acts[a.hold_at - 1][12:14]
            h = []
            for _ in range(a.hold_steps): env.step(hold); h.append(int(bool(env.success)))
            r["hold_end_success"] = h[-1]; r["hold_frac"] = float(np.mean(h))
        print(json.dumps(r), flush=True); res.append(r)
    print("EXACT", sum(r["exact"] for r in res), "/", len(res))
    if a.out: Path(a.out).write_text(json.dumps(res, indent=1))
main()
