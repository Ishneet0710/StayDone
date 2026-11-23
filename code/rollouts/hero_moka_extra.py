"""Extra moka-pot hero frames (pi0.5 held-out task 16 trial 1), 3/4 camera, 1024px, fresh-env replays checked against
the logged trace: CONTINUE frames at 150 and 440..470, and a HOLD branch extended to step 470 (stop at 280, then zero
motion with the gripper at its last command) rendered at the same steps.  Writes raw full frames to
paper/latex/figures/assets/hero/pi05_task16_trial1_mokapot/extra_raw/ (crops are made afterwards)."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hero_assets as H
from libero.libero import benchmark

ep = H.EPISODES[0]; OD = H.OUT / ep["name"] / "extra_raw"; OD.mkdir(parents=True, exist_ok=True)
acts, tr_log = H.load(ep); tr_log = [bool(x) for x in tr_log]
STOP, STEPS = 280, [150, 440, 450, 460, 470]
suite = benchmark.get_benchmark_dict()["libero_10"](); task = suite.get_task(16); init = suite.get_task_init_states(16)[0]
info = {}
for branch in ("continue", "hold"):
    env, _ = H.get_libero_env(task, 256, 42)
    env.reset(); env.set_init_state(init)
    for _ in range(10):
        env.step([0.0] * 6 + [-1.0])
    sim = env.env.sim
    tgt = np.array([np.mean([sim.data.body_xpos[i][k] for i in range(1, sim.model.nbody)
                             if not any(s in (sim.model.body_id2name(i) or "") for s in ("robot", "gripper", "mount"))]) for k in range(3)])
    tgt[2] = max(tgt[2], 0.85); H.setup_cams(sim, tgt)       # identical camera to the existing hero renders
    tr = []
    for f in range(1, max(STEPS) + 1):
        if branch == "continue" or f <= STOP:
            a = np.asarray(acts[f - 1]).tolist()
        else:
            a = [0.0] * 6 + [float(np.asarray(acts[STOP - 1])[-1])]
        _, _, done, _ = env.step(a); tr.append(bool(done))
        if f in STEPS:
            Image.fromarray(H.render(sim, "threequarter")).save(OD / f"threequarter_{branch}_f{f}.png")
    n = max(STEPS) if branch == "continue" else STOP
    info[branch] = dict(replay_matches_log_upto=n, match=tr[:n] == tr_log[:n], success_at={f: tr[f - 1] for f in STEPS})
    env.close()
json.dump(info, open(OD / "replay_check.json", "w"), indent=1)
print(json.dumps(info))
