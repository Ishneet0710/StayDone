"""Hold replays at ARBITRARY stop steps (same procedure as fresh_hold.py: fresh env per replay, replay logged actions to the stop
step, check against the logged trace, then 100-step zero-motion hold with the gripper at its last command).
  python hold_custom.py POLICY SHARD NSHARDS NAME STOPS.json      STOPS.json = {"<task>_<trial>": stop_step}
Output: data/checks/fresh_hold_custom/<NAME>/<policy>/<task>_t<trial>.json"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from fresh_hold import load_ep, Q, HOLD

def main():
    pol, SH, NS, name, sf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    sys.path.insert(0, "/mnt/nas/ishneet/qplan/FastWAM")
    from libero.libero import benchmark
    from experiments.libero.libero_utils import get_libero_env, get_libero_dummy_action
    WAIT, DUMMY = (30, get_libero_dummy_action()) if pol == "fastwam" else (10, [0.0] * 6 + [-1.0])
    od = Q / "data/checks/fresh_hold_custom" / name / pol; od.mkdir(parents=True, exist_ok=True)
    ST = json.load(open(sf)); suite = benchmark.get_benchmark_dict()["libero_10"]()
    for key in sorted(ST)[SH::NS]:
        t, k = map(int, key.split("_")); s = int(ST[key]); f = od / f"{t}_t{k}.json"
        if f.exists(): continue
        acts, tr_log = load_ep(pol, t, k); task = suite.get_task(t); init = suite.get_task_init_states(t)[0]
        if os.environ.get("NORENDER") == "1":   # renderer-free (physics identical; validated in verifier/replay_trace.py)
            import pathlib
            from libero.libero import get_libero_path
            from libero.libero.envs.env_wrapper import ControlEnv
            env = ControlEnv(bddl_file_name=str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                             has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False); env.seed(42)
        else:
            env, _ = get_libero_env(task, 64, 42)
        if getattr(env, "noise", 0): env.noise = 0
        env.reset(); env.set_init_state(init)
        for _ in range(WAIT): env.step(DUMMY)
        tr = []
        for a in acts[:s]:
            _, _, done, _ = env.step(np.asarray(a).tolist()); tr.append(bool(done))
        g = float(np.asarray(acts[s - 1])[-1]); hold = []
        for _ in range(HOLD):
            _, _, done, _ = env.step([0.0] * 6 + [g]); hold.append(bool(done))
        env.close()
        r = dict(task=t, trial=k, stop=s, success_at_stop=bool(tr[-1]), logged_at_stop=bool(tr_log[s - 1]), success_after_hold=bool(hold[-1]),
                 hold_ever_false=bool(not all(hold)), replay_matches_log=tr == [bool(x) for x in tr_log[:s]])
        json.dump(r, open(f, "w")); print(json.dumps(r), flush=True)

if __name__ == "__main__":
    main()
