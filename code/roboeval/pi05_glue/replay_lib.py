"""Replay helpers for RoboEval (sim venv). Exact replay of logged actions from the same seed (verified 12/12 + all test eps).
stop_hold(env, seed, acts, S): replay the first S logged actions, then freeze for `hold` steps (ee delta 0 = current pose,
grippers = last command). One call returns the three persistent-success quantities:
  pred_at_stop  : success predicate true right after step S
  all_hold      : true at every step of the hold
  end           : true at the end of the hold  (primary metric)
For a controller's own stop step S* use acts = the logged actions of that attempt (any S <= len(acts))."""
import os, sys
import numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/repo/src")

def make_envs_factory():
    from roboeval_solution.sim import speedups
    speedups.install_shared_gl(); speedups.install(); speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface = submission.Interface.from_dict({"action_mode": {"absolute": False, "ee": True}, "control_frequency": 20,
        "observation": {"proprioception": True, "cameras": [{"name": "head", "resolution": [64, 64], "rgb": True, "depth": False}]}})
    cache = {}
    def get(fam):
        if fam not in cache: cache[fam] = submission.make_env(fam, "PositionAndOrientation", iface)
        speedups.set_render(cache[fam], False)
        return cache[fam]
    return get

def stop_hold(env, seed, acts, S, hold=100):
    env.reset(seed=int(seed))
    tr = []
    for a in acts[:S]:
        env.step(a); tr.append(int(bool(env.success)))
    h_act = np.zeros_like(acts[0]); h_act[12:14] = acts[S - 1][12:14]
    h = []
    for _ in range(hold):
        env.step(h_act); h.append(int(bool(env.success)))
    return {"S": int(S), "pred_at_stop": bool(tr[-1]), "all_hold": bool(all(h)), "end": bool(h[-1]), "hold": "".join(map(str, h)),
            "prefix_trace": np.asarray(tr, np.uint8)}
