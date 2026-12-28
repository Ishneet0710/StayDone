"""Generate glue/rollout_v2.py from repo/scripts/rollout.py (v2: time clamp, action/clause/object logging, optional hold).
Env vars read by rollout_v2.py:
  EXT_FRAC (default 1.5)  horizon = EXT_FRAC * normal limit, unless HORIZON_EXTRA>0: horizon = normal + HORIZON_EXTRA
  CLAMP (1) clamp episode_step sent to the server at the normal limit
  TRACE_DIR  per-episode npz: succ, actions, clauses, objpos
  FRAME_DIR  optional: frames every 10 steps, all 5 cameras (FRAME_CAMS=a,b keeps only those)
  FRAME_JPEG (0) 1-100: store frames as JPEG bytes (padded uint8 rows, plus <camera>_len); 0 = raw
  HOLD_AFTER (0=off) once success held this many consecutive steps: stop policy, zero ee delta + last gripper cmd
  HOLD_STEPS (100)
"""
import argparse
from pathlib import Path

root = Path('/mnt/nas/ishneet/qplan/roboeval')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, default=root / 'repo/scripts/rollout.py')
parser.add_argument('--output', type=Path, default=root / 'glue/rollout_v2.py')
args = parser.parse_args()
src = args.source.read_text()
source_modules = str(args.source.resolve().parents[1] / 'src')

def rep(a,b,cnt=1):
    global src
    assert src.count(a)==cnt,(a,src.count(a))
    src=src.replace(a,b)
rep('sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))',
f'sys.path.insert(0, {source_modules!r})' + '''
EXT_FRAC = float(os.environ.get("EXT_FRAC", "1.5"))
HORIZON_EXTRA = int(os.environ.get("HORIZON_EXTRA", "0"))
CLAMP = int(os.environ.get("CLAMP", "1"))
HOLD_AFTER = int(os.environ.get("HOLD_AFTER", "0"))
HOLD_STEPS = int(os.environ.get("HOLD_STEPS", "100"))
FRAME_DIR = Path(os.environ["FRAME_DIR"]) if os.environ.get("FRAME_DIR") else None
TRACE_DIR = Path(os.environ["TRACE_DIR"]) if os.environ.get("TRACE_DIR") else None
SNAP_EVERY = 10
FRAME_JPEG = int(os.environ.get("FRAME_JPEG", "0"))
FRAME_CAMS = [c for c in os.environ.get("FRAME_CAMS", "").split(",") if c]


def pack_jpeg(frames):
    """HWC uint8 RGB frames -> (n, longest) uint8 rows of JPEG bytes, and each row's length."""
    import cv2
    rows = []
    for x in frames:
        x = np.moveaxis(x, 0, -1) if x.shape[0] == 3 else x
        ok, b = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, FRAME_JPEG])
        assert ok
        rows.append(b.reshape(-1))
    n = np.array([len(b) for b in rows])
    out = np.zeros((len(rows), n.max()), np.uint8)
    for i, b in enumerate(rows):
        out[i, :len(b)] = b
    return out, n


def clause_row(env, family):
    """(clauses, objpos): the parts of RoboEval's _success predicate, evaluated read-only on the current state.
    Value 1 = the clause is VIOLATED (blocks success) unless noted. See RoboEval/roboeval/envs/*.py _success."""
    from roboeval.const import HandSide
    rb = env.robot
    def holds(obj, side):
        return bool(rb.is_gripper_holding_object(obj, side))
    def pos(o):
        return [float(x) for x in o.body.get_position()]
    if family == "StackTwoBlocks":  # manipulation.py:92-110
        bl = sorted(env.blocks, key=lambda b: b.body.get_position()[2])
        c = [not bl[0].is_colliding(env.table), not bl[1].is_colliding(bl[0]), bl[1].is_colliding(env.table),
             any(holds(b, s) for b in env.blocks for s in rb.grippers)]
        return [float(x) for x in c], pos(env.blocks[0]) + pos(env.blocks[1])
    if family == "CubeHandover":  # manipulation.py:287-309; clauses are NOT violations here: right_hold, left_hold, table
        r, l = holds(env.cube, HandSide.RIGHT), holds(env.cube, HandSide.LEFT)
        ig = env.initial_gripper
        ig = 0 if ig is None else (1 if ig == HandSide.LEFT else 2)
        return [float(r), float(l), float(env.cube.is_colliding(env.table)), float(ig)], pos(env.cube)
    if family == "PickSingleBookFromTable":  # stack_books.py:290-299
        b = env.books[0]
        c = [b.body.get_position()[2] < 0.77, b.is_colliding(env.book_shelf.counter), b.is_colliding(env._floor),
             not any(holds(b, s) for s in rb.grippers)]
        return [float(x) for x in c], pos(b)
    if family == "LiftPot":  # lift_pot.py:64-84
        from pyquaternion import Quaternion
        from roboeval.envs import lift_pot as lp
        p = env.kitchenpot
        pz = p.body.get_position()[2]
        up = np.array([0, 0, 1]); right = np.array([0, -1, 0])
        ku = Quaternion(p.body.get_quaternion()).rotate(up)
        phi = np.arccos(np.clip(np.dot(ku, right), -1.0, 1.0)); theta = np.arccos(np.clip(np.dot(ku, up), -1.0, 1.0))
        c = [p.is_colliding(env.cabinet_1), p.is_colliding(env.cabinet_2), pz < lp.SUCCESS_HEIGHT,
             np.abs(phi - np.pi / 2) > lp.SUCCESS_ROT or theta > np.pi / 2,
             not holds(p, HandSide.LEFT), not holds(p, HandSide.RIGHT)]
        return [float(x) for x in c], pos(p)
    return [], []
''')
rep('self.max_steps = int(round(BUDGET_SECONDS[job["family"]] * 20))',
'''self.norm_steps = int(round(BUDGET_SECONDS[job["family"]] * 20))
        self.max_steps = self.norm_steps + HORIZON_EXTRA if HORIZON_EXTRA > 0 else int(round(self.norm_steps * EXT_FRAC))
        self.succ, self.acts, self.cl, self.op, self.snaps, self.snap_t = [], [], [], [], {}, []
        self.run, self.hold_on, self.hold_start, self.frozen = 0, False, None, None
        self.init_hash = None''')
rep('"episode_step": self.t,  # env clock',
    '"episode_step": min(self.t, self.norm_steps) if CLAMP else self.t,  # env clock')
# initial-state fingerprint (after reset, before the first policy request)
rep('''        pre = job.get("prefix")
        if pre is not None and len(pre):
            self._replay(np.asarray(pre, np.float32))
        self._request()''','''        pre = job.get("prefix")
        if pre is not None and len(pre):
            self._replay(np.asarray(pre, np.float32))
        import hashlib
        _c, _o = clause_row(env, job["family"])
        self.init_hash = hashlib.md5(np.asarray(list(_o) + list(np.asarray(self.obs["proprioception"], np.float64)),
                                                np.float64).tobytes()).hexdigest()[:12]
        self.init_obj = _o
        self._request()''')
rep('''        action = np.asarray(self.plan_exec[self.executed], np.float32).copy()
        action[12:14] = (action[12:14] > self.grip_thr).astype(np.float32)''','''        if self.hold_on:  # hold: ee delta 0 (= current pose; deltas compose with the current ee pose), gripper = last cmd
            action = self.frozen.copy()
        else:
            action = np.asarray(self.plan_exec[self.executed], np.float32).copy()
            action[12:14] = (action[12:14] > self.grip_thr).astype(np.float32)
        self.acts.append(action.copy())''')
rep('''        success = env.success
        self._exit()''','''        success = bool(env.success)
        self.succ.append(int(success))
        _c, _o = clause_row(env, self.job["family"])
        self.cl.append(_c); self.op.append(_o)
        self._exit()''')
rep('''        speedups.set_render(env, a.record or self.executed >= self.n_exec)''',
    '''        speedups.set_render(env, a.record or self.executed >= self.n_exec or (self.t + 1) % SNAP_EVERY == 0)''')
rep('''        self.t += 1
        if self.ctl is None:''','''        self.t += 1
        self.run = self.run + 1 if success else 0
        if HOLD_AFTER and not self.hold_on and self.run >= HOLD_AFTER:
            self.hold_on, self.hold_start = True, self.t
            self.frozen = np.zeros_like(action)
            self.frozen[12:14] = action[12:14]
        if self.t % SNAP_EVERY == 0 and FRAME_DIR is not None:
            self.snap_t.append(self.t)
            for c in FRAME_CAMS or a.record_cameras:
                self.snaps.setdefault(c, []).append(np.asarray(self.obs[f"rgb_{c}"], np.uint8).copy())
        if self.ctl is None:''')
rep('''        if success:
            self.termination = "success"
        elif terminated:''','''        if bool(env.fail):  # env.terminate = success or fail; only fail ends a continued episode
''' + '''            self.termination = "fail"
        elif False:''')
rep('''        elif self.t >= self.max_steps:
            self.termination = "budget"''','''        elif self.hold_on and self.t >= self.hold_start + HOLD_STEPS:
            self.termination = "hold_end"
        elif self.t >= self.max_steps:
            self.termination = "budget"''')
rep('''            if self.executed >= self.n_exec:
                self._request()
            return None''','''            if self.executed >= self.n_exec and not self.hold_on:
                self._request()
            return None''')
rep('cams = list(dict.fromkeys(meta["cameras"] + record_cams))','cams = list(dict.fromkeys(meta["cameras"] + args.record_cameras))')
rep('''        job = self.job
        ep = {''','''        job = self.job
        succ = np.asarray(self.succ, np.uint8)
        fs = int(np.argmax(succ)) + 1 if succ.any() else -1
        tag = f"{job['family']}_{job['seed']}_r{job.get('repeat', 0)}"
        if TRACE_DIR is not None:
            TRACE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(TRACE_DIR / f"{tag}.npz", succ=succ, actions=np.stack(self.acts).astype(np.float32),
                                clauses=np.asarray(self.cl, np.float32), objpos=np.asarray(self.op, np.float32),
                                init_obj=np.asarray(self.init_obj, np.float32))
        if FRAME_DIR is not None:
            FRAME_DIR.mkdir(parents=True, exist_ok=True)
            if FRAME_JPEG and self.snap_t:
                packed = {c: pack_jpeg(v) for c, v in self.snaps.items()}
                np.savez(FRAME_DIR / f"{tag}.npz", t=np.asarray(self.snap_t), succ=succ, **{c: q[0] for c, q in packed.items()},
                         **{c + "_len": q[1] for c, q in packed.items()})
            else:
                np.savez_compressed(FRAME_DIR / f"{tag}.npz", t=np.asarray(self.snap_t), succ=succ,
                                    **{c: np.stack(v) for c, v in self.snaps.items()})
        ep = {
            "cont": {"norm_steps": self.norm_steps, "max_steps": self.max_steps, "first_success": fs,
                     "succ": "".join(map(str, succ.tolist())), "final_termination": self.termination,
                     "hold_start": self.hold_start, "init_hash": self.init_hash, "tag": tag},''')
args.output.write_text(src)
