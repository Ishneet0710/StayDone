import sys
src=open('/mnt/nas/ishneet/qplan/roboeval/repo/scripts/rollout.py').read()
def rep(a,b,cnt=1):
    global src
    assert src.count(a)==cnt,(a,src.count(a))
    src=src.replace(a,b)
rep('sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))',
    'sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/repo/src")\nEXT_FRAC = float(os.environ.get("EXT_FRAC", "1.5"))\nFRAME_DIR = Path(os.environ["FRAME_DIR"]) if os.environ.get("FRAME_DIR") else None\nSNAP_EVERY = 10')
rep('self.max_steps = int(round(BUDGET_SECONDS[job["family"]] * 20))',
    'self.norm_steps = int(round(BUDGET_SECONDS[job["family"]] * 20))\n        self.max_steps = int(round(self.norm_steps * EXT_FRAC))\n        self.succ, self.snaps, self.snap_t = [], {}, []')
rep('''        speedups.set_render(env, a.record or self.executed >= self.n_exec)''',
    '''        speedups.set_render(env, a.record or self.executed >= self.n_exec or (self.t + 1) % SNAP_EVERY == 0)''')
rep('''        success = env.success
        self._exit()''','''        success = bool(env.success)
        self.succ.append(int(success))
        self._exit()''')
rep('''        self.t += 1
        if self.ctl is None:''','''        self.t += 1
        if self.t % SNAP_EVERY == 0 and FRAME_DIR is not None:
            self.snap_t.append(self.t)
            for c in self.cams:
                self.snaps.setdefault(c, []).append(np.asarray(self.obs[f"rgb_{c}"], np.uint8).copy())
        if self.ctl is None:''')
rep('''        if success:
            self.termination = "success"
        elif terminated:''','''        if bool(env.fail):  # env.terminate = success or fail; only fail ends a continued episode''')
rep('''        job = self.job
        ep = {''','''        job = self.job
        succ = np.asarray(self.succ, np.uint8)
        fs = int(np.argmax(succ)) + 1 if succ.any() else -1  # 1-based step at which success first held
        if FRAME_DIR is not None:
            FRAME_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(FRAME_DIR / f"{job['family']}_{job['seed']}.npz", t=np.asarray(self.snap_t),
                                succ=succ, **{c: np.stack(v) for c, v in self.snaps.items()})
        ep = {
            "cont": {"norm_steps": self.norm_steps, "max_steps": self.max_steps, "first_success": fs,
                     "succ": "".join(map(str, succ.tolist())), "final_termination": self.termination},''')
rep('cams = list(dict.fromkeys(meta["cameras"] + record_cams))','cams = list(dict.fromkeys(meta["cameras"] + args.record_cameras))')
rep('for c in self.cams:\n                self.snaps','for c in self.args.record_cameras:\n                self.snaps')
open('/mnt/nas/ishneet/qplan/roboeval/glue/rollout_cont.py','w').write(src)
