"""TOPReward-32B on video PREFIXES cut at a decision step (same jobs and conventions as verifier/robometer_prefix.py):
frames 0..cut (frame i = observation after i env steps), agentview (left half), clean base-task instruction, panel sampling
sample_idx(cut+1) = every 10 steps + last, panel TopReward prompts and readouts unchanged (s_top, yn, m_last).
Only the forward calls the readouts use are run: s_top = mean(m[-3:]) - mean(m[:3]), m_last = m[-1] over prefix_lengths(n),
yn on the whole prefix. The calls are independent single forwards, so the values are identical to TopReward.score
(checked against the stored held-out full-video scores with cut=699).
usage (panel env + topreward_env): CUDA_VISIBLE_DEVICES=a,b python topreward_prefix.py JOBS.json [JOBS2.json ...]
episodes are claimed dynamically (claims/ dir, dead-PID claims are reclaimed), so any number of lanes can run.
out: verifier/topreward_prefix/<run>/task<t>_trial<k>_c<cut>.json
     {comps: {s_top, yn, m_last}, m: {prefix_len: margin}, n_frames, cut, secs}"""
import json, os, sys, time
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, "/mnt/nas/ishneet/qplan/reward_panel/code")
from common import TASKS, sample_idx
import importlib.util as iu
sp = iu.spec_from_file_location("vcommon", "/mnt/nas/ishneet/qplan/verifier/common.py"); VC = iu.module_from_spec(sp); sp.loader.exec_module(VC)
OUT = __import__("pathlib").Path(os.environ.get("TP_OUT", str(VC.V / "topreward_prefix"))); CL = OUT / "claims"; CL.mkdir(parents=True, exist_ok=True)

jobs = [j for f in sys.argv[1:] for j in json.load(open(f))]
eps = {}
for j in jobs:
    eps.setdefault((j["policy"], j["split"], j["task_id"], j["trial"]), []).append(j["cut"])


def outf(run, t, k, c): return OUT / run / f"task{t}_trial{k}_c{c}.json"


def alive(pid):
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True


def claim(key):
    f = CL / ("_".join(map(str, key)) + ".claim")
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd); return f
    except FileExistsError:
        try: pid = int(f.read_text())
        except Exception: return None
        if pid != os.getpid() and not alive(pid):
            f.unlink(missing_ok=True); return claim(key)
        return None


from models import REG, vid, prefix_lengths, PRE
S = REG["topreward_32b"]()
print("lanes model loaded; episodes", len(eps), "jobs", len(jobs), flush=True)
vids = {}; done_n = 0
for key, cuts in eps.items():
    pol, split, t, k = key; run = VC.RUNS[(pol, split)]
    todo = [c for c in sorted(set(cuts)) if not outf(run, t, k, c).exists()]
    if not todo: continue
    cf = claim(key)
    if cf is None: continue
    if run not in vids: vids[run] = VC.videos(run)
    v = vids[run].get((t, k))
    if v is None: print("NO VIDEO", key, flush=True); cf.unlink(missing_ok=True); continue
    c = cv2.VideoCapture(v); allfr = []
    while True:
        ok, im = c.read()
        if not ok: break
        allfr.append(Image.fromarray(cv2.cvtColor(im[:, :256], cv2.COLOR_BGR2RGB)))
    instr = TASKS[VC.BASE[t]]
    (OUT / run).mkdir(parents=True, exist_ok=True)
    for cut in todo:
        t0 = time.time(); fr = allfr[: cut + 1]; T = len(fr)
        sub = [fr[i] for i in sample_idx(T)]; n = len(sub)
        pl = prefix_lengths(n); need = sorted(set(pl[:3] + pl[-3:]))
        m = {p: S.margin(sub[:p], instr) for p in need}
        yn = S.yn(sub, instr)
        s_top = float(np.mean([m[p] for p in pl[-3:]]) - np.mean([m[p] for p in pl[:3]]))
        r = dict(comps=dict(s_top=s_top, yn=float(yn), m_last=float(m[pl[-1]])), m={str(p): float(x) for p, x in m.items()},
                 n_frames=n, T=T, cut=cut, secs=time.time() - t0)
        of = outf(run, t, k, cut); json.dump(r, open(str(of) + ".tmp", "w")); os.rename(str(of) + ".tmp", of)
        done_n += 1
        print(f"{run} {of.name} {r['secs']:.1f}s n={n}", flush=True)
    cf.unlink(missing_ok=True)
print("lane finished, scored", done_n, flush=True)
