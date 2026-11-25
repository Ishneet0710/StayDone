import os, sys, time, hashlib
import numpy as np
sys.path.insert(0, os.environ["RHO_ENVDIR"]); sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/rho/glue")
import rollout_rho as RR
task = sys.argv[1]; mode = sys.argv[2]  # reuse | fresh
def state_hash(w, raw):
    sim = w.sim; d = sim._mojo.data
    parts = [np.asarray(raw["proprioception"], np.float64), np.asarray(d.qpos, np.float64), np.asarray(d.qvel, np.float64), np.asarray(d.ctrl, np.float64), np.asarray(d.act, np.float64) if d.act.size else np.zeros(0)]
    return hashlib.md5(np.concatenate(parts).tobytes()).hexdigest()[:10], np.concatenate(parts)
w = RR.make_wrapper(task)
rows = {}
for seed in range(4900000, 4900006):
    hs = []
    for att in range(3):
        if mode == "fresh" and (seed != 4900000 or att > 0):
            try: w.sim.close()
            except Exception as e: print("close", e)
            t0 = time.time(); w = RR.make_wrapper(task); tc = time.time() - t0
        raw, _ = w.sim.reset(seed=seed); h, v = state_hash(w, raw); hs.append(h)
        # dirty the env like an episode would
        for _ in range(40): w.sim.step(np.random.uniform(-.02, .02, w.sim.action_space.shape).astype(np.float32) + np.asarray(raw["proprioception"][:0].tolist() or 0, np.float32) if False else w.sim.action_space.sample()*0)
    print(task, mode, seed, hs, "identical" if len(set(hs)) == 1 else "DIFF", flush=True)
