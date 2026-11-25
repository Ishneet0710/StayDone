"""Reset determinism: fresh env reset(seed) vs reused (dirty) env reset(seed). Compares full MuJoCo state."""
import sys, os, json, time
import numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/repo/src")
from roboeval_solution.sim import speedups
from roboeval_solution.data.tasks import TASK_FAMILIES
speedups.install_shared_gl(); speedups.install(); speedups.install_lazy_render()
from roboeval.challenge import submission
iface = submission.Interface.from_dict({"action_mode": {"absolute": False, "ee": True}, "control_frequency": 20,
    "observation": {"proprioception": True, "cameras": [{"name": "head", "resolution": [64, 64], "rgb": True, "depth": False}]}})
def state(env):
    d = env._mojo.data
    return {k: np.array(getattr(d, k), dtype=np.float64).copy() for k in ("qpos", "qvel", "qacc_warmstart", "ctrl", "act") if hasattr(d, k)}
def diff(a, b):
    return {k: (float(np.abs(a[k] - b[k]).max()) if a[k].size else 0.0) for k in a}
rng = np.random.default_rng(0)
out = []
for fam in TASK_FAMILIES:
    t0 = time.time(); reused = submission.make_env(fam, "PositionAndOrientation", iface); tm = time.time() - t0
    speedups.set_render(reused, False)
    for seed in [5000000 + i for i in range(3)]:
        fresh = submission.make_env(fam, "PositionAndOrientation", iface); speedups.set_render(fresh, False)
        fresh.reset(seed=seed); sf = state(fresh)
        del fresh
        # dirty the reused env: reset another seed, run random actions, then reset(seed)
        reused.reset(seed=seed + 777)
        for _ in range(40): reused.step(rng.uniform(-0.02, 0.02, size=14).astype(np.float32))
        reused.reset(seed=seed); sr = state(reused)
        # same env, reset twice in a row with the same seed
        reused.reset(seed=seed); s2 = state(reused)
        d = diff(sf, sr); d2 = diff(sr, s2)
        out.append({"fam": fam, "seed": seed, "fresh_vs_reused_max": max(d.values()), "reused_vs_reused2_max": max(d2.values()), "per_key": d, "make_env_s": tm})
        print(fam, seed, "fresh-vs-dirty reused:", {k: f"{v:.2e}" for k, v in d.items()}, "| back-to-back:", f"{max(d2.values()):.2e}", flush=True)
json.dump(out, open("/mnt/nas/ishneet/qplan/roboeval/runs/reset_test.json", "w"), indent=1)
