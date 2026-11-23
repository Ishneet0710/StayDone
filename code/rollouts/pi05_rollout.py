"""pi0.5 (openpi) client for LIBERO-Plus: fixed-horizon rollout recorder (train half) and success-terminated eval (held-out).

  source /mnt/nas/ishneet/qplan/env_plus.sh; export QPLAN_CLEAN_PROMPT=1
  export PYTHONPATH=$PYTHONPATH:/mnt/nas/ishneet/qplan/third_party/openpi/packages/openpi-client/src:/mnt/nas/ishneet/qplan/third_party/pi05_client_deps
  python pi05_rollout.py --mode rollout --run pi05_fixedH --split train --trials 3 --port 8100 --worker 0
  python pi05_rollout.py --mode eval    --run pi05_eval_frozen --split heldout --port 8100

rollout: no stop at success (700 steps after the wait), saves per-episode agentview|wrist mp4 (eval format, panel reads left half),
         npz (224 images every 2nd step, states, all actions) and oracle labels success_at_end / success_once / first_success_step.
eval:    standard protocol, stop at success, 700-step cap, 1 trial per instance, init state 0, no videos.
Conventions = openpi examples/libero/main.py (10 wait steps, replan 5, resize_with_pad 224) + engine 1 (clean prompt, init state 0,
env seed 42, 700 steps).  Resumable; any number of workers share a run dir (atomic claim by mkdir).
"""
import argparse, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np

sys.path.insert(0, "/mnt/nas/ishneet/qplan/FastWAM")
from openpi_client import image_tools, websocket_client_policy
from libero.libero import benchmark
from experiments.libero.libero_utils import LIBERO_ENV_RESOLUTION, get_libero_env, save_rollout_video

DATA = Path("/mnt/nas/ishneet/qplan/data")
DUMMY = [0.0] * 6 + [-1.0]


def quat2axisangle(quat):
    quat = quat.copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def prep(obs):
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    i224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    w224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(wr, 224, 224))
    state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])).astype(np.float32)
    return img, wr, i224, w224, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rollout", "eval"], required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["train", "heldout"], required=True)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--limit", type=int, default=0, help="first N instances only (smoke)")
    ap.add_argument("--max_steps", type=int, default=700)
    ap.add_argument("--wait", type=int, default=10)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--rev", action="store_true")
    ap.add_argument("--probe_every", type=int, default=0, help="candidate-diversity probe: every K env steps at a replan, draw N extra chunks (recorded, not executed)")
    ap.add_argument("--trace_only", action="store_true", help="rollout mode: keep videos + small npz (per-step success trace, state, actions), skip the 224 image arrays")
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--inst_file", default="", help="json list of instances (default: the split)")
    ap.add_argument("--official_prompt", action="store_true",
                    help="bridging row: official LIBERO-Plus prompts (perturbation suffix kept), i.e. no QPLAN_CLEAN_PROMPT")
    args = ap.parse_args()
    if args.official_prompt:
        os.environ.pop("QPLAN_CLEAN_PROMPT", None)   # get_libero_env reads it at call time
    else:
        assert os.environ.get("QPLAN_CLEAN_PROMPT") == "1"
    split = json.loads((DATA / "splits/liberoplus_split.json").read_text())
    insts = json.loads(Path(args.inst_file).read_text()) if args.inst_file else split[args.split][: args.limit or None]
    jobs = [(r, k) for k in range(args.trials) for r in insts]
    if args.rev:
        jobs = jobs[::-1]
    run = DATA / "rollouts" / args.run
    for d in ("claims", "done", "videos", "ep"):
        (run / d).mkdir(parents=True, exist_ok=True)
    rollout = args.mode == "rollout"
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", args.port)
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    env, cur = None, None
    for r, k in jobs:
        tid = r["task_id"]; name = f"task{tid}_trial{k}"
        if (run / "done" / name).exists():
            continue
        try:
            os.mkdir(run / "claims" / name)
        except FileExistsError:
            continue
        try:
            if cur != tid:
                if env is not None:
                    env.close()
                task = suite.get_task(tid)
                init_states = suite.get_task_init_states(tid)
                env, instr = get_libero_env(task, LIBERO_ENV_RESOLUTION, 42)
                cur = tid
            t0 = time.time()
            env.reset(); obs = env.set_init_state(init_states[0])
            for _ in range(args.wait):
                obs, _, done, _ = env.step(DUMMY)
            plan, t, first, done = [], 0, -1, False; probes, probes_exec = [], []; succ_trace = []
            rec = dict(i=[], w=[], tt=[], st=[], act=[]); replay = []; n_inf = 0; inf_s = 0.0
            while t < args.max_steps:
                img, wr, i224, w224, state = prep(obs)
                if rollout:
                    replay.append(dict(image=img, wrist_image=wr))
                    rec["st"].append(state)
                    if t % 2 == 0:
                        rec["i"].append(i224); rec["w"].append(w224); rec["tt"].append(t)
                if not plan:
                    ts = time.time()
                    out = client.infer({"observation/image": i224, "observation/wrist_image": w224,
                                        "observation/state": state, "prompt": str(instr)})
                    inf_s += time.time() - ts; n_inf += 1
                    plan = [a for a in out["actions"][: args.replan]]
                    if args.probe_every and t % args.probe_every == 0:
                        el = {"observation/image": i224, "observation/wrist_image": w224, "observation/state": state, "prompt": str(instr)}
                        probes.append(np.stack([client.infer(el)["actions"] for _ in range(args.n_samples)]))   # [N,10,7], new noise per call (server rng splits)
                        probes_exec.append(np.asarray(out["actions"]))
                a = np.asarray(plan.pop(0), np.float32)
                obs, _, done, _ = env.step(a.tolist())
                if rollout:
                    rec["act"].append(a); succ_trace.append(bool(done))
                t += 1
                if done and first < 0:
                    first = t
                if done and not rollout:
                    break
            succ_end = bool(done)
            meta = dict(task_id=tid, trial=k, base=r["base"], axis=r["axis"], instruction=instr, success_at_end=succ_end,
                        success_once=first > 0, first_success_step=first, T=t, n_infer=n_inf, infer_mean_s=inf_s / max(n_inf, 1),
                        wall_s=time.time() - t0, mode=args.mode, key=f"rollouts/{args.run}/ep/{name}.npz")
            if probes:
                (run / "probes").mkdir(exist_ok=True)
                np.savez_compressed(run / "probes" / f"{name}.npz", cand=np.stack(probes), executed=np.stack(probes_exec))
            if rollout:
                if args.trace_only:
                    np.savez_compressed(run / "ep" / f"{name}.npz", succ_trace=np.asarray(succ_trace, bool), state=np.stack(rec["st"]),
                                        actions=np.stack(rec["act"]), instruction=instr)   # succ_trace[i] = env `done` after step i+1
                else:
                    np.savez_compressed(run / "ep" / f"{name}.npz", img=np.stack(rec["i"]), wrist=np.stack(rec["w"]),
                                        tt=np.asarray(rec["tt"], np.int32), state=np.stack(rec["st"]), actions=np.stack(rec["act"]),
                                        succ_trace=np.asarray(succ_trace, bool), instruction=instr)
                save_rollout_video(str(run / "videos"), replay, name, success=succ_end, task_description=instr)
            with open(run / f"episodes_w{args.worker}.jsonl", "a") as f:
                f.write(json.dumps(meta) + "\n")
            (run / "done" / name).touch()
            print(f"{name} succ_end={succ_end} first={first} T={t} wall={meta['wall_s']:.0f}s inf={meta['infer_mean_s']*1e3:.0f}ms", flush=True)
        except Exception:
            traceback.print_exc()
            os.rmdir(run / "claims" / name)
            cur = None
    if env is not None:
        env.close()
    print("worker done", flush=True)


if __name__ == "__main__":
    main()
