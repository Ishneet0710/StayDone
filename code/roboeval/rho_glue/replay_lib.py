"""Replay helpers for Rho/RoboEval (rho venv, env RHO_ENVDIR set). Fresh env per replay (RoboEval reset() is not idempotent, see STATUS).
stop_hold(task, seed, acts, S, hold=100): replay the first S logged env actions open-loop from sim.reset(seed), then freeze for `hold`
steps (last commanded absolute ee targets + gripper cmds = acts[S-1]; the same freeze as the G2 hold test). Returns
  pred_at_stop : success predicate true right after step S
  all_hold     : true at every step of the hold
  end          : true at the end of the hold (primary)
  prefix_trace : per-step success of the replayed prefix (to compare with the logged trace)."""
import os, sys
import numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/rho/glue")
_inst = False

def install():
    global _inst
    if _inst: return
    import speedups
    speedups.install_shared_gl(); speedups.install(); speedups.install_lazy_render(); _inst = True

def fresh_env(task):
    import rollout_rho as RR, speedups
    install()
    w = RR.make_wrapper(task); speedups.set_render(w.sim, False)
    return w

def stop_hold(task, seed, acts, S, hold=100, w=None):
    own = w is None
    if own: w = fresh_env(task)
    sim = w.sim
    sim.reset(seed=int(seed))
    tr = []
    for a in acts[:S]:
        sim.step(a); tr.append(int(bool(sim.success)))
    h_act = np.asarray(acts[S - 1]).copy(); h = []
    for _ in range(hold):
        sim.step(h_act); h.append(int(bool(sim.success)))
    if own: sim.close()
    return {"S": int(S), "pred_at_stop": bool(tr[-1]), "all_hold": bool(all(h)), "end": bool(h[-1]), "hold": "".join(map(str, h)),
            "prefix_trace": np.asarray(tr, np.uint8)}
