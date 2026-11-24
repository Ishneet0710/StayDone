"""Release-and-retract persistence check: replay the logged actions to the stop step (fresh env, renderer-free), then OPEN the gripper
for 5 steps without moving, LIFT the end effector (+z) for 5 steps with the gripper open, then hold still 100 steps with the gripper open;
record the success predicate at the end (and at the stop), and the achieved lift (eef z change).
  python release_retract.py POLICY SHARD NSHARDS NAME JOBS.json   (JOBS = {"<task>_<trial>": stop})
Output: data/checks/release_retract/<NAME>/<policy>/<task>_t<trial>.json"""
import json, os, sys, pathlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from fresh_hold import load_ep, Q
OPEN, LIFT, LIFT_A, HOLD = 5, 5, 1.0, 100

def main():
    pol, SH, NS, name, jf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    sys.path.insert(0, "/mnt/nas/ishneet/qplan/FastWAM")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    from experiments.libero.libero_utils import get_libero_dummy_action
    WAIT, DUMMY = (30, get_libero_dummy_action()) if pol == "fastwam" else (10, [0.0] * 6 + [-1.0])
    od = Q / "data/checks/release_retract" / name / pol; od.mkdir(parents=True, exist_ok=True)
    J = json.load(open(jf)); suite = benchmark.get_benchmark_dict()["libero_10"]()
    for key in sorted(J)[SH::NS]:
        t, k = map(int, key.split("_")); s = int(J[key]); f = od / f"{t}_t{k}.json"
        if f.exists(): continue
        acts, tr_log = load_ep(pol, t, k); task = suite.get_task(t); init = suite.get_task_init_states(t)[0]
        env = ControlEnv(bddl_file_name=str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                         has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False); env.seed(42)
        if getattr(env, "noise", 0): env.noise = 0
        env.reset(); env.set_init_state(init)
        for _ in range(WAIT): env.step(DUMMY)
        tr = []
        for a in acts[:s]:
            obs, _, done, _ = env.step(np.asarray(a).tolist()); tr.append(bool(done))
        z0 = float(obs["robot0_eef_pos"][2]); seq = []
        for _ in range(OPEN): obs, _, done, _ = env.step([0.0] * 6 + [-1.0]); seq.append(bool(done))
        for _ in range(LIFT): obs, _, done, _ = env.step([0, 0, LIFT_A, 0, 0, 0, -1.0]); seq.append(bool(done))
        z1 = float(obs["robot0_eef_pos"][2])
        for _ in range(HOLD): obs, _, done, _ = env.step([0.0] * 6 + [-1.0]); seq.append(bool(done))
        env.close()
        r = dict(task=t, trial=k, stop=s, success_at_stop=bool(tr[-1]), success_after_release_retract=bool(seq[-1]), lift_m=z1 - z0,
                 ever_false=not all(seq), replay_matches_log=tr == [bool(x) for x in tr_log[:s]])
        json.dump(r, open(f, "w")); print(json.dumps(r), flush=True)

if __name__ == "__main__":
    main()
