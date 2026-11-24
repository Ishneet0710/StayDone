"""Standard-LIBERO rollouts with the `if done: break` removed (breadth experiment "delete the break").

Runs in the FastWAM venv with standard LIBERO:
  source /mnt/nas/ishneet/qplan/breadth/code/env_sim.sh
  python nobreak_run.py --policy pi05 --port 8100 --suites libero_spatial --tasks 0,1 --trials 5 --out .../results_pilot

Per episode (one JSON per episode, results/<policy>/<suite>/task<k>_trial<j>.json):
  official LIBERO protocol of the policy's own harness (init state = trial index, wait steps, replan, image preprocessing,
  env seed), instruction = task.language, then EXACTLY cap+200 policy steps with NO break at success.
  `success_trace[i]` = env `done` (= _check_success) returned by the env after policy step i+1 (wait steps excluded).
cap = official LIBERO max steps (spatial 220, object 280, goal 300, 10 520), the same value in openpi / OpenVLA / OpenVLA-OFT.

Policies:
  pi05, pi0fast : openpi websocket server (client does the openpi examples/libero/main.py preprocessing, replan 5, wait 10, env seed 7)
  oft           : OpenVLA-OFT websocket server (server does OFT preprocessing; chunk 8; wait 10; env seed 0; per-suite checkpoint)
  fastwam       : in-process FastWAM (repo eval: replan 10, wait 30, env seed 42, sigma_shift 5.0 for the original release)
Sharding: --shard i --num_shards n over the flat job list (resumable: existing JSONs are skipped).
"""
import argparse, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np

CAPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
EXTRA = 200
SUITES = list(CAPS)
OPENPI_CLIENT = "/mnt/nas/ishneet/qplan/third_party/openpi/packages/openpi-client/src"
CLIENT_DEPS = "/mnt/nas/ishneet/qplan/third_party/pi05_client_deps"
for p in (OPENPI_CLIENT, CLIENT_DEPS):
    if p not in sys.path:
        sys.path.append(p)
DUMMY = [0.0] * 6 + [-1.0]


def quat2axisangle(quat):
    quat = quat.copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


# ----------------------------------------------------------------------------------------------- policy adapters
class OpenPI:
    """Identical preprocessing to openpi examples/libero/main.py (resize_with_pad 224, replan 5, wait 10, env seed 7)."""
    name = "openpi"; wait = 10; env_seed = 7; replan = 5

    def __init__(self, port, label, replan=None):
        from openpi_client import image_tools, websocket_client_policy
        if replan: self.replan = replan
        self.it = image_tools
        self.c = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
        self.settings = dict(harness="openpi examples/libero/main.py", policy=label, resize=224, replan_steps=self.replan, wait_steps=10, env_seed=7,
                             init_state="initial_states[trial]")

    def new_episode(self, suite, task_id, trial): pass

    def chunk(self, obs, instr, suite):
        it = self.it
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = it.convert_to_uint8(it.resize_with_pad(img, 224, 224))
        wr = it.convert_to_uint8(it.resize_with_pad(wr, 224, 224))
        el = {"observation/image": img, "observation/wrist_image": wr,
              "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
              "prompt": str(instr)}
        out = self.c.infer(el)["actions"]
        assert len(out) >= self.replan
        return [np.asarray(a).tolist() for a in out[: self.replan]]


class OFT:
    """OpenVLA-OFT: client sends the 180-rotated 256px frames + 8-d state; server runs OFT's own prepare_observation/get_action."""
    name = "oft"; wait = 10; env_seed = 0; replan = 8

    def __init__(self, port, label):
        from openpi_client import websocket_client_policy
        self.c = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
        self.settings = dict(harness="openvla-oft experiments/robot/libero/run_libero_eval.py", policy=label, num_open_loop_steps=8,
                             num_images_in_input=2, use_proprio=True, use_l1_regression=True, center_crop=True, wait_steps=10, env_seed=0,
                             init_state="initial_states[trial]", ckpt="per-suite moojink/openvla-7b-oft-finetuned-libero-<suite>")

    def new_episode(self, suite, task_id, trial): pass   # server asserts the right per-suite checkpoint is served on every request

    def chunk(self, obs, instr, suite):
        el = {"suite": suite, "prompt": str(instr),
              "full_image": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
              "wrist_image": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
              "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))}
        return [np.asarray(a).tolist() for a in self.c.infer(el)["actions"]]


class FastWAM:
    name = "fastwam"; wait = 30; env_seed = 42; replan = 10

    def __init__(self, port, label):
        sys.path.insert(0, "/mnt/nas/ishneet/qplan/qplan_code")
        from qplan.policy import load_policy
        self.E, self.cfg, self.model, self.proc, self.H, self.w, self.h = load_policy()
        self.settings = dict(harness="FastWAM experiments/libero/eval_libero_single.py (_predict_action_chunk)", policy=label,
                             ckpt="fastwam_release/libero_uncond_2cam224.pt", replan_steps=int(self.cfg.EVALUATION.replan_steps),
                             wait_steps=int(self.cfg.EVALUATION.num_steps_wait), env_seed=int(self.cfg.seed), sigma_shift=5.0,
                             num_inference_steps=int(self.cfg.EVALUATION.num_inference_steps), binarize_gripper=bool(self.cfg.EVALUATION.binarize_gripper),
                             noise_seed=int(self.cfg.seed), official_caps="400/400/400/700 (this run uses 220/280/300/520 +200)")
        assert self.settings["replan_steps"] == self.replan and self.settings["wait_steps"] == self.wait
        self.env_seed = self.settings["env_seed"]

    def new_episode(self, suite, task_id, trial): pass

    def chunk(self, obs, instr, suite):
        act, _, _ = self.E._predict_action_chunk(obs=obs, task_description=instr, model=self.model, processor=self.proc, cfg=self.cfg,
                                                 action_horizon=self.H, input_w=self.w, input_h=self.h, model_device="cuda")
        return act[: self.replan].tolist()


POLICIES = {"pi05": (OpenPI, "pi05_libero"), "pi0fast": (OpenPI, "pi0_fast_libero"), "oft": (OFT, "openvla-oft per-suite"), "fastwam": (FastWAM, "fastwam uncond")}


# ----------------------------------------------------------------------------------------------- env
def make_env(task, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.seed(seed)
    return env, task.language


def run_episode(env, pol, init_state, instr, suite, horizon):
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(pol.wait):
        obs, _, done_wait, _ = env.step(DUMMY)
    plan, trace, n_inf, inf_s = [], [], 0, 0.0
    for _ in range(horizon):
        if not plan:
            t0 = time.time()
            plan = list(pol.chunk(obs, instr, suite)); inf_s += time.time() - t0; n_inf += 1
        obs, _, done, _ = env.step(plan.pop(0))
        trace.append(int(bool(done)))          # NO break at success
    return trace, bool(done_wait), n_inf, inf_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=list(POLICIES))
    ap.add_argument("--out", default="/mnt/nas/ishneet/qplan/breadth/results")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--trials", type=int, default=50, help="rollouts per task (init states 0..trials-1)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("--offset_frac", type=float, default=0.0, help="rotate this shard job list to start at this fraction (parallel launcher starting mid-list)")
    ap.add_argument("--reverse", action="store_true", help="process this shard in reverse order (second launcher working from the end)")
    ap.add_argument("--replan", type=int, default=0, help="openpi only: override replan steps (default official 5)")
    args = ap.parse_args()
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from libero.libero import benchmark
    cls, label = POLICIES[args.policy]
    tasks = [int(x) for x in args.tasks.split(",")]
    jobs = [(s, k, j) for s in args.suites.split(",") for k in tasks for j in range(args.trials)][args.shard::args.num_shards]
    if args.offset_frac:
        o = int(len(jobs) * args.offset_frac); jobs = jobs[o:] + jobs[:o]
    if args.reverse:
        jobs = jobs[::-1]
    out = Path(args.out) / (args.label or args.policy)
    todo = [(s, k, j) for s, k, j in jobs if not (out / s / f"task{k}_trial{j}.json").exists()]
    print(f"{args.policy}: {len(jobs)} jobs in shard, {len(todo)} to do", flush=True)
    if not todo:
        return
    pol = cls(args.port, label, args.replan) if cls is OpenPI and args.replan else cls(args.port, label)
    suites, cur, env = {}, None, None
    for s, k, j in todo:
        if (out / s / f"task{k}_trial{j}.json").exists():
            continue   # finished meanwhile by another launcher
        try:
            if s not in suites:
                suites[s] = benchmark.get_benchmark_dict()[s]()
            if cur != (s, k):
                if env is not None:
                    env.close()
                task = suites[s].get_task(k)
                init = suites[s].get_task_init_states(k)
                env, instr = make_env(task, pol.env_seed)
                cur = (s, k)
            t0 = time.time()
            pol.new_episode(s, k, j)
            cap = CAPS[s]
            trace, dw, n_inf, inf_s = run_episode(env, pol, init[j], instr, s, cap + EXTRA)
            fs = next((i + 1 for i, v in enumerate(trace) if v), -1)
            rec = dict(policy=args.policy, suite=s, task_id=k, trial=j, instruction=instr, cap=cap, horizon=cap + EXTRA,
                       first_success_step=fs, done_at_wait_end=dw, success_trace=trace, n_infer=n_inf,
                       infer_mean_s=inf_s / max(n_inf, 1), wall_s=time.time() - t0, settings=pol.settings,
                       note="success_trace[i]=env done after policy step i+1 (wait steps excluded); no break at success")
            (out / s).mkdir(parents=True, exist_ok=True)
            tmp = out / s / f".task{k}_trial{j}.json.tmp{os.getpid()}"
            tmp.write_text(json.dumps(rec)); tmp.rename(out / s / f"task{k}_trial{j}.json")
            print(f"{s} task{k} trial{j} reached<=cap={any(trace[:cap])} at_cap={bool(trace[cap-1])} at_end={bool(trace[-1])} first={fs} "
                  f"wall={rec['wall_s']:.0f}s inf={rec['infer_mean_s']*1e3:.0f}ms", flush=True)
        except Exception as e:
            traceback.print_exc(); cur = None
            if 'out of memory' in str(e).lower():
                print('OOM: exiting so the launcher can be restarted', flush=True); sys.exit(3)
            try: env.close()
            except Exception: pass
            env = None


if __name__ == "__main__":
    main()
