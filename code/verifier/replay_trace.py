"""Recover per-step success traces by replaying logged executed actions open-loop in the sim (CPU only).
Same env construction as the rollout scripts: init state 0, env seed, dummy wait steps, then the 700 logged actions.
usage (source env_plus.sh first; QPLAN_CLEAN_PROMPT=1):
  python replay_trace.py --policy fastwam|pi05 --run RUN --eps "task_trial,task_trial,..." [--check]
writes verifier/traces/<run>/task<t>_trial<k>.npy (bool[700], trace[i] = env done after step i+1)."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/FastWAM")
from libero.libero import benchmark
from experiments.libero.libero_utils import LIBERO_ENV_RESOLUTION, get_libero_env, get_libero_dummy_action

R = Path("/mnt/nas/ishneet/qplan/data/rollouts")
OUT = Path("/mnt/nas/ishneet/qplan/verifier/traces")
CHK = Path("/mnt/nas/ishneet/qplan/verifier/traces_check")

def load(policy, run, t, k):
    if policy == "fastwam":
        z = np.load(R / run / "libero_10" / f"task{t}" / f"trial{k:03d}.npz", allow_pickle=True)
        return z["actions_exec"], (z["success_trace"] if "success_trace" in z.files else None)
    z = np.load(R / run / "ep" / f"task{t}_trial{k}.npz", allow_pickle=True)
    return z["actions"], (z["succ_trace"] if "succ_trace" in z.files else None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--eps", required=True); ap.add_argument("--check", action="store_true")
    ap.add_argument("--res", type=int, default=64, help="camera resolution (physics unaffected; small = fast)")
    a = ap.parse_args()
    wait, seed = (30, 42) if a.policy == "fastwam" else (10, 42)
    dummy = get_libero_dummy_action() if a.policy == "fastwam" else [0.0] * 6 + [-1.0]
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    (OUT / a.run).mkdir(parents=True, exist_ok=True)
    env, cur = None, None
    for e in a.eps.split(","):
        t, k = map(int, e.replace("task", "").split("_trial"))
        out = (CHK if a.check else OUT) / a.run / f"task{t}_trial{k}.npy"; out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and not a.check: continue
        acts, ref = load(a.policy, a.run, t, k)
        if cur != t:
            if env is not None:
                try: env.close()
                except Exception: pass
            task = suite.get_task(t); init = suite.get_task_init_states(t)
            try:
                if a.res > 0: env, _ = get_libero_env(task, a.res, seed)
                else:   # no renderer at all (physics identical; much faster, no EGL)
                    import pathlib
                    from libero.libero import get_libero_path
                    from libero.libero.envs.env_wrapper import ControlEnv
                    env = ControlEnv(bddl_file_name=str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                                     has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
                    env.seed(seed)
                    if getattr(env, "noise", 0): env.noise = 0   # sensor-noise axis only blurs the camera image
                cur = t
            except Exception as ex:
                print(f"task{t}_trial{k} ENV FAIL {type(ex).__name__}", flush=True); env, cur = None, None; continue
        env.reset(); env.set_init_state(init[0])
        for _ in range(wait): env.step(dummy)
        tr = []
        for act in acts:
            _, _, done, _ = env.step(np.asarray(act).tolist()); tr.append(bool(done))
        tr = np.asarray(tr, bool); np.save(out, tr)
        msg = f"task{t}_trial{k} once={tr.any()} first={int(tr.argmax())+1 if tr.any() else -1} end={tr[-1]}"
        if ref is not None: msg += f" | ref match={np.array_equal(ref, tr)} mismatch={int((ref != tr).sum())}"
        print(msg, flush=True)
    if env is not None: env.close()

if __name__ == "__main__":
    main()
