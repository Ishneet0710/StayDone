"""RoboEval rollouts for Rho: Rho's own RoboevalWrapper obs/action conversion + websocket policy server (rho_server.py).
Env vars:
  MODE        stop (default, Rho/RoboEval standard: end at first success or env.fail) | cont (continue past success until horizon or env.fail)
  NORM        normal step limit (250 = Rho's RoboEval protocol: 250 steps for every task)
  EXT_FRAC    horizon = round(NORM*EXT_FRAC) in cont mode (default 1.5)
  HORIZON_EXTRA >0: horizon = NORM + HORIZON_EXTRA (cont mode)
  HOLD_AFTER  (0=off) once success held this many consecutive steps: freeze the last commanded ee targets + grippers (HOLD_MODE=cmd)
  HOLD_STEPS  (100)
  TRACE_DIR   per-episode npz: succ, actions (env-format 20-d), clauses, objpos, init_obj
  SPEEDUPS    1 (default): bit-exact gripper-holding cache + lazy render (copied from the pi0.5 glue)
Policy has no time input (checked: obs keys = 3 images, state, task string), so there is nothing to clamp.
usage: rollout_rho.py --port P --tasks lift_pot ... --episodes-per-task N --seed-start S --workers W --out DIR [--repeats-per-seed R] [--gpu G]
seed per episode = seed_start + task_index*100000 + i  (task_index = index in the canonical 8-task list); the env is reset with sim.reset(seed=seed).
"""
import os, sys, json, time, argparse, hashlib, multiprocessing as mp
from pathlib import Path
import numpy as np

TASKS = ["lift_pot", "lift_tray", "pack_box", "pick_single_book_from_table", "rotate_valve", "stack_single_book_shelf",
         "stack_two_blocks", "cube_handover"]
MODE = os.environ.get("MODE", "stop"); NORM = int(os.environ.get("NORM", "250"))
EXT_FRAC = float(os.environ.get("EXT_FRAC", "1.5")); HORIZON_EXTRA = int(os.environ.get("HORIZON_EXTRA", "0"))
HOLD_AFTER = int(os.environ.get("HOLD_AFTER", "0")); HOLD_STEPS = int(os.environ.get("HOLD_STEPS", "100"))
TRACE_DIR = Path(os.environ["TRACE_DIR"]) if os.environ.get("TRACE_DIR") else None
SPEEDUPS = int(os.environ.get("SPEEDUPS", "1"))
FRESH = int(os.environ.get("FRESH", "1"))  # fresh env per episode: RoboEval reset() is not idempotent (state after reset depends on the previous episode: qvel/qpos/warmstart differ), so env reuse leaks
FRAME_DIR = Path(os.environ["FRAME_DIR"]) if os.environ.get("FRAME_DIR") else None  # frames every 10 steps (obs after t=10,20,..), 3 cams, 224x224 uint8 CHW
FRAME_JPEG = int(os.environ.get("FRAME_JPEG", "0"))  # quality 1-100: store frames as JPEG bytes (padded uint8 rows + lengths); 0 = raw
SNAP_EVERY = 10
CAMS = ["head", "left_wrist", "right_wrist"]
EXEC = 16
if MODE == "stop": HORIZON = NORM
else: HORIZON = NORM + HORIZON_EXTRA if HORIZON_EXTRA > 0 else int(round(NORM * EXT_FRAC))


def clause_row(env, task):
    """(clauses, objpos): the parts of RoboEval's _success at the Rho-pinned commit (7199e5c), read-only. 1 = clause VIOLATED (blocks success),
    except cube_handover where [right_hold, left_hold, cube_on_floor, initial_gripper(0 none,1 left,2 right)] are raw."""
    from roboeval.const import HandSide
    rb = env.robot
    holds = lambda o, s: bool(rb.is_gripper_holding_object(o, s))
    pos = lambda o: [float(x) for x in o.body.get_position()]
    if task == "stack_two_blocks":
        bl = sorted(env.blocks, key=lambda b: b.body.get_position()[2])
        c = [not bl[0].is_colliding(env.table), not bl[1].is_colliding(bl[0]), bl[1].is_colliding(env.table),
             any(holds(b, s) for b in env.blocks for s in rb.grippers)]
        return [float(x) for x in c], pos(env.blocks[0]) + pos(env.blocks[1])
    if task == "cube_handover":
        r, l = holds(env.cube, HandSide.RIGHT), holds(env.cube, HandSide.LEFT)
        ig = env.initial_gripper; ig = 0 if ig is None else (1 if ig == HandSide.LEFT else 2)
        return [float(r), float(l), float(env.cube.is_colliding(env._floor)), float(ig)], pos(env.cube)
    if task == "pick_single_book_from_table":
        b = env.books[0]
        c = [b.body.get_position()[2] < 0.77, b.is_colliding(env.book_shelf.counter), b.is_colliding(env._floor),
             not any(holds(b, s) for s in rb.grippers)]
        return [float(x) for x in c], pos(b)
    if task == "stack_single_book_shelf":
        b = env.books[0]
        c = [not (b.is_colliding(env.book_shelf.lower_shelf_body) or b.is_colliding(env.book_shelf.upper_shelf_body)),
             any(holds(b, s) for s in rb.grippers)]
        return [float(x) for x in c], pos(b)
    if task == "lift_pot":
        from pyquaternion import Quaternion
        from roboeval.envs import lift_pot as lp
        p = env.kitchenpot; pz = p.body.get_position()[2]
        up = np.array([0, 0, 1]); right = np.array([0, -1, 0])
        ku = Quaternion(p.body.get_quaternion()).rotate(up)
        phi = np.arccos(np.clip(np.dot(ku, right), -1.0, 1.0)); theta = np.arccos(np.clip(np.dot(ku, up), -1.0, 1.0))
        c = [p.is_colliding(env.cabinet_1), p.is_colliding(env.cabinet_2), pz < lp.SUCCESS_HEIGHT,
             np.abs(phi - np.pi / 2) > lp.SUCCESS_ROT or theta > np.pi / 2]
        return [float(x) for x in c], pos(p)
    if task == "lift_tray":
        t = env.breakfast_tray
        c = [not holds(t, HandSide.LEFT), not holds(t, HandSide.RIGHT), t.is_colliding(env.table)]
        return [float(x) for x in c], pos(t)
    if task == "pack_box":
        st = np.asarray(env.packing_box.get_state(), float)
        tol = env._TOLERANCE
        return [float(abs(st[0]) > tol), float(abs(st[1]) > tol)], [float(x) for x in st[:2]]
    if task == "rotate_valve":
        st = [float(v.get_state()) for v in env.valves]
        return [float(s <= 0.10) for s in st], st
    raise ValueError(task)


def pack_jpeg(frames):
    """CHW uint8 RGB frames -> (n, longest) uint8 rows of JPEG bytes, and each row's length. About 15 times smaller than raw."""
    import cv2
    rows = []
    for x in frames:
        ok, b = cv2.imencode(".jpg", cv2.cvtColor(np.moveaxis(x, 0, -1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, FRAME_JPEG])
        assert ok
        rows.append(b.reshape(-1))
    n = np.array([len(b) for b in rows])
    out = np.zeros((len(rows), n.max()), np.uint8)
    for i, b in enumerate(rows): out[i, :len(b)] = b
    return out, n


def unpack_jpeg(rows, lengths):
    """The inverse of pack_jpeg: (n, C, H, W) uint8 RGB."""
    import cv2
    return np.stack([np.moveaxis(cv2.cvtColor(cv2.imdecode(r[:n], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), -1, 0) for r, n in zip(rows, lengths)])


def make_wrapper(task):
    sys.path.insert(0, os.environ["RHO_ENVDIR"])
    from env import RoboevalEnvConfig, RoboevalWrapper
    import yaml
    envcfg = yaml.safe_load(open(os.environ["RHO_ENVDIR"] + "/configs/ee_6d_pos/environment.yaml"))
    cfg = RoboevalEnvConfig(task_name=task, action_space=envcfg["action_space"], max_episode_steps=NORM,
                            observation_mapping=envcfg["observation_mapping"], device="cpu")
    return RoboevalWrapper(cfg)


def run_episode(w, client, task, seed, repeat):
    import torch
    sim = w.sim
    if SPEEDUPS:
        from speedups import set_render
    pre = lambda on: set_render(sim, on) if SPEEDUPS else None
    pre(True)
    raw, _ = sim.reset(seed=seed)
    objs = lambda: clause_row(sim, task)
    c0, o0 = objs()
    d = sim._mojo.data   # full physics state right after reset (+ object clause values + proprio)
    init_hash = hashlib.md5(np.concatenate([np.asarray(list(o0), np.float64), np.asarray(raw["proprioception"], np.float64), np.asarray(d.qpos, np.float64),
                                            np.asarray(d.qvel, np.float64), np.asarray(d.qacc_warmstart, np.float64)]).tobytes()).hexdigest()[:12]
    snaps, snap_t = {c: [] for c in CAMS}, []
    succ, acts, cl, op = [], [], [], []
    queue, frozen, hold_start, run, term = [], None, None, 0, "budget"
    first_req = True; chunk_idx = 0
    t = 0
    while t < HORIZON:
        if not queue:
            obs = w._process_input(raw)  # Rho's own wrapper: images /255 (1,1,H,W,C as the wrapper builds them), 20-d ee-6d state, task string
            inp = {k: np.asarray(obs[k].cpu().numpy()) for k in ("observation.image.0", "observation.image.1", "observation.image.2", "observation.state")}
            inp["task"] = obs["task"][0]
            inp["noise_seed"] = (seed * 1000003 + repeat * 10007 + chunk_idx) % (2**31)
            if first_req: inp["_reset_"] = True; first_req = False
            out = client.infer(inp)
            chunk = np.asarray(out["action"])  # (32, 20)
            chunk_idx += 1
            queue = [w._process_output(torch.from_numpy(a[None]).float()) for a in chunk[:EXEC]]
        a = queue.pop(0)
        if hold_start is not None:
            a = frozen.copy()
        pre(len(queue) == 0 or (FRAME_DIR is not None and (t + 1) % SNAP_EVERY == 0))  # render only when needed (policy request or saved frame)
        raw, _, _, _, info = sim.step(a)
        t += 1
        if FRAME_DIR is not None and t % SNAP_EVERY == 0:
            snap_t.append(t)
            for c in CAMS: snaps[c].append(np.asarray(raw[f"rgb_{c}"], np.uint8).copy())
        s = bool(sim.success)
        succ.append(int(s)); acts.append(a.copy())
        c, o = objs(); cl.append(c); op.append(o)
        run = run + 1 if s else 0
        if HOLD_AFTER and hold_start is None and run >= HOLD_AFTER:
            hold_start = t; frozen = a.copy()
        if bool(sim.fail): term = "fail"; break
        if MODE == "stop" and s: term = "success"; break
        if hold_start is not None and t >= hold_start + HOLD_STEPS: term = "hold_end"; break
        if bool(sim.truncate): term = "unhealthy"; break
        if len(queue) == 0 and t < HORIZON:
            pre(True)
            # the observation for the next request was rendered by the step above; nothing to do
    succ = np.asarray(succ, np.uint8)
    fs = int(np.argmax(succ)) + 1 if succ.any() else -1
    tag = f"{task}_{seed}_r{repeat}"
    if TRACE_DIR is not None:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TRACE_DIR / f"{tag}.npz", succ=succ, actions=np.stack(acts).astype(np.float32),
                            clauses=np.asarray(cl, np.float32), objpos=np.asarray(op, np.float32), init_obj=np.asarray(o0, np.float32))
    if FRAME_DIR is not None:
        FRAME_DIR.mkdir(parents=True, exist_ok=True)
        if FRAME_JPEG and snap_t:
            packed = {c: pack_jpeg(v) for c, v in snaps.items()}
            np.savez(FRAME_DIR / f"{tag}.npz", t=np.asarray(snap_t), succ=succ, **{c: p[0] for c, p in packed.items()},
                     **{c + "_len": p[1] for c, p in packed.items()})
        else:
            np.savez_compressed(FRAME_DIR / f"{tag}.npz", t=np.asarray(snap_t), succ=succ, **{c: np.stack(v) for c, v in snaps.items()})
    return dict(tag=tag, task=task, seed=seed, repeat=repeat, steps=t, first_success=fs, termination=term, init_hash=init_hash,
                succ="".join(map(str, succ.tolist())), hold_start=hold_start, norm=NORM, horizon=HORIZON, mode=MODE)


def worker(wid, jobs, port, outdir, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu) if gpu is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
    if SPEEDUPS:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import speedups; speedups.install_shared_gl(); speedups.install(); speedups.install_lazy_render()
    from rho_client.websocket_client_policy import WebsocketClientPolicy
    client = WebsocketClientPolicy(host="localhost", port=port)
    ws = {}
    f = open(f"{outdir}/episodes_w{wid}.jsonl", "a")
    for task, seed, rep in jobs:
        t0 = time.time()
        try:
            if FRESH or task not in ws: ws[task] = make_wrapper(task)
            r = run_episode(ws[task], client, task, seed, rep)
            if FRESH:
                ws[task].sim.close(); del ws[task]; import gc; gc.collect()
        except Exception as e:
            import traceback; traceback.print_exc()
            r = dict(tag=f"{task}_{seed}_r{rep}", task=task, seed=seed, repeat=rep, error=repr(e))
        r["wall"] = time.time() - t0
        f.write(json.dumps(r) + "\n"); f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True); ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--episodes-per-task", type=int, default=10); ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out", required=True)
    ap.add_argument("--repeats-per-seed", type=int, default=1); ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--ep-offset", type=int, default=0); ap.add_argument("--wid-base", type=int, default=0)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(t, a.seed_start + TASKS.index(t) * 100000 + i, r) for i in range(a.ep_offset, a.ep_offset + a.episodes_per_task)
            for t in a.tasks for r in range(a.repeats_per_seed)]
    # skip finished
    done = set()
    for f in Path(a.out).glob("episodes_w*.jsonl"):
        for l in open(f):
            d = json.loads(l)
            if "error" not in d: done.add((d["task"], d["seed"], d["repeat"]))
    jobs = [j for j in jobs if j not in done]
    shards = [jobs[i::a.workers] for i in range(a.workers)]
    mp.set_start_method("spawn")
    ps = [mp.Process(target=worker, args=(a.wid_base + i, shards[i], a.port, a.out, a.gpu)) for i in range(a.workers) if shards[i]]
    t0 = time.time()
    [p.start() for p in ps]; [p.join() for p in ps]
    print("DONE", len(jobs), "episodes in", time.time() - t0, "s", flush=True)

if __name__ == "__main__":
    main()
