"""Cut-verifier positives (locked protocol sec. 4): render the exact first-success frame (obs after step s) of training-pool rollouts
by open-loop replay with the collection cameras/resolution; also renders the last check tick before s (or s itself if s%10==0)
and compares it with the stored frame (pixel check).
usage: render_first.py POLICY JOBS.json OUTDIR SHARD NSHARD    jobs: [{"split","tag","s"}] -> OUTDIR/<tag>.npz {s, head, left_wrist, right_wrist, vt, vdiff}"""
import sys, json, os, time
from pathlib import Path
import numpy as np
pol, jf, od, sh, ns = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
od.mkdir(parents=True, exist_ok=True)
R = Path("/mnt/nas/ishneet/qplan/roboeval"); D = R / "runs/coll" if pol == "pi05" else R / "rho/runs/coll"
CAMS = ["head", "left_wrist", "right_wrist"]
if pol == "pi05":
    sys.path.insert(0, str(R / "repo/src")); sys.path.insert(0, str(R / "glue"))
    from roboeval_solution.sim import speedups
    speedups.install_shared_gl(); speedups.install(); speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface = submission.Interface.from_dict({"action_mode": {"absolute": False, "ee": True}, "control_frequency": 20,
        "observation": {"proprioception": True, "cameras": [{"name": c, "resolution": [256, 256], "rgb": True, "depth": False}
                                                             for c in ["head", "left_wrist", "right_wrist", "front", "external"]]}})
    cache = {}
    def env_of(fam):
        if fam not in cache: cache[fam] = submission.make_env(fam, "PositionAndOrientation", iface)
        return cache[fam]
    def setr(e, on): speedups.set_render(e, on)
    def reset(e, seed): e.reset(seed=int(seed))
    def step(e, a): return e.step(a)[0]
    close = lambda e: None
else:
    sys.path.insert(0, str(R / "rho/glue")); import replay_lib as RL, speedups
    def env_of(fam): return RL.fresh_env(fam).sim
    def setr(e, on): speedups.set_render(e, on)
    def reset(e, seed): e.reset(seed=int(seed))
    def step(e, a): return e.step(a)[0]
    close = lambda e: e.close()
for j in json.load(open(jf))[sh::ns]:
    of = od / f"{j['tag']}.npz"
    if of.exists(): continue
    t0 = time.time(); fam, seed, _ = j["tag"].rsplit("_", 2); s = int(j["s"])
    z = np.load(D / j["split"] / "trace" / f"{j['tag']}.npz"); acts = z["actions"]
    fz = np.load(D / j["split"] / "frames" / f"{j['tag']}.npz"); st = list(fz["t"])
    vt = (s // 10) * 10
    e = env_of(fam); setr(e, False); reset(e, seed); got = {}
    for i, a in enumerate(acts[:s]):
        t = i + 1; setr(e, t in (s, vt))
        o = step(e, a)
        if t in (s, vt): got[t] = {c: np.asarray(o[f"rgb_{c}"], np.uint8).copy() for c in CAMS}
    vdiff = vmean = vfrac = -1.0
    if vt >= 10 and vt in st:
        k = st.index(vt); dd = [np.abs(got[vt][c].astype(int) - fz[c][k].astype(int)) for c in CAMS]
        vdiff = float(max(d.max() for d in dd)); vmean = float(np.mean([d.mean() for d in dd])); vfrac = float(np.mean([(d > 2).mean() for d in dd]))
    np.savez(str(of) + ".tmp.npz", s=s, vt=vt, vdiff=vdiff, vmean=vmean, vfrac=vfrac, **{c: got[s][c] for c in CAMS}); os.replace(str(of) + ".tmp.npz", of)
    close(e); print(j["tag"], s, "vdiff", vdiff, "vmean", round(vmean, 3), "vfrac>2", round(vfrac, 4), f"{time.time()-t0:.1f}s", flush=True)
