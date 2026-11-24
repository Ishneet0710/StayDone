"""(a) settled-positive control: for every TRAINING rollout that reaches success, replay the logged actions to the first success step s
(fresh env, 256 px cameras as in the rollouts; trace checked against the log), then hold still 100 steps (zero motion, gripper at its last
command), recording agentview|wrist frames at hold offsets 10, 20, ..., 100 (the check cadence) and the success flag at every hold step.
Frames are written through the rollouts' own save_rollout_video (same overlay + mp4 encoding as the rollout videos).
  python hold_settle.py POLICY SHARD NSHARDS     (env_plus.sh, QPLAN_CLEAN_PROMPT=1, MUJOCO_EGL_DEVICE_ID)
Output: data/checks/hold_settle/<policy>/task<t>_trial<k>.{mp4,json}"""
import json, sys, glob, os
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from fresh_hold import Q
sys.path.insert(0, "/mnt/nas/ishneet/qplan/FastWAM")
RUN = {"fastwam": "fresh_fixedH", "pi05": "pi05_fixedH"}; HOLD = 100


def load(pol, t, k):
    R = Q / "data/rollouts" / RUN[pol]
    if pol == "fastwam":
        z = np.load(R / "libero_10" / f"task{t}" / f"trial{k:03d}.npz", allow_pickle=True); return z["actions_exec"]
    z = np.load(R / "ep" / f"task{t}_trial{k}.npz", allow_pickle=True); return z["actions"]


def main():
    pol, SH, NS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    from libero.libero import benchmark
    from experiments.libero.libero_utils import get_libero_env, get_libero_dummy_action, get_libero_image, save_rollout_video, LIBERO_ENV_RESOLUTION
    WAIT, DUMMY = (30, get_libero_dummy_action()) if pol == "fastwam" else (10, [0.0] * 6 + [-1.0])
    lab = json.load(open(Q / "data/rollouts" / RUN[pol] / "oracle_labels.json"))
    eps = sorted((d["task_id"], d["trial"], d["first_success_step"]) for d in lab.values() if d["first_success_step"] and d["first_success_step"] > 0)
    od = Q / "data/checks/hold_settle" / pol; od.mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    for t, k, s in eps[SH::NS]:
        f = od / f"task{t}_trial{k}.json"
        if f.exists(): continue
        acts = load(pol, t, k); task = suite.get_task(t); init = suite.get_task_init_states(t)[0]
        tr_log = np.load(Q / f"verifier/traces/{RUN[pol]}/task{t}_trial{k}.npy")
        env, instr = get_libero_env(task, LIBERO_ENV_RESOLUTION, 42)
        env.reset(); env.set_init_state(init)
        for _ in range(WAIT): obs, _, _, _ = env.step(DUMMY)
        tr = []
        for a in acts[:s]:
            obs, _, done, _ = env.step(np.asarray(a).tolist()); tr.append(bool(done))
        g = float(np.asarray(acts[s - 1])[-1]); frames = [get_libero_image(obs)]; flags = []
        for h in range(1, HOLD + 1):
            obs, _, done, _ = env.step([0.0] * 6 + [g]); flags.append(bool(done))
            if h % 10 == 0: frames.append(get_libero_image(obs))
        env.close()
        tmp = od / "tmp" / f"task{t}_trial{k}"; tmp.mkdir(parents=True, exist_ok=True)
        mp4 = save_rollout_video(str(tmp), frames, f"task{t}_trial{k}", success=True, task_description=instr)
        os.replace(mp4, od / f"task{t}_trial{k}.mp4"); os.rmdir(tmp)
        json.dump(dict(task=t, trial=k, first_success=s, frame_offsets=[0] + list(range(10, HOLD + 1, 10)), success_during_hold=flags,
                       replay_matches_log=tr == [bool(x) for x in tr_log[:s]]), open(f, "w"))
        print(t, k, s, all(flags), flush=True)


if __name__ == "__main__":
    main()
