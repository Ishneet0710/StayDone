"""Shared episode list, video loading, job construction for the reward-model panel (LIBERO-Plus clean-prompt FastWAM rollouts)."""
import os, re, json, random, numpy as np, cv2
from PIL import Image
ROOT = "/mnt/nas/ishneet/qplan"
BASE = os.environ.get("RP_BASE", f"{ROOT}/results/liberoplus_clean/libero_10")
OUT = os.environ.get("RP_OUT", f"{ROOT}/results/reward_panel")
STEP = 10   # same as TOPReward gate1b: one frame every 10 env steps (+ last frame); frame index == env step
# LIBERO-10 clean instructions (same table as topreward_gate1b/tr_core.py), index = LIBERO-10 base task
TASKS = ["put both the alphabet soup and the tomato sauce in the basket",
 "put both the cream cheese box and the butter in the basket",
 "turn on the stove and put the moka pot on it",
 "put the black bowl in the bottom drawer of the cabinet and close it",
 "put the white mug on the left plate and put the yellow and white mug on the right plate",
 "pick up the book and place it in the back compartment of the caddy",
 "put the white mug on the plate and put the chocolate pudding to the right of the plate",
 "put both the alphabet soup and the cream cheese box in the basket",
 "put both moka pots on the stove",
 "put the yellow and white mug in the microwave and close it"]

def _meta():
    m = {}
    for l in open(f"{ROOT}/libero_plus_subset.txt"):
        if l.startswith("#") or l.startswith("suite"): continue
        s, i, ax, df, nm = l.strip().split(",")
        b = [k for k, t in enumerate(TASKS) if "_" + t.replace(" ", "_") + "_" in nm or nm.endswith("_" + t.replace(" ", "_"))]
        assert len(b) == 1, nm
        m[int(i)] = dict(axis=ax, difficulty=int(df), name=nm, base=b[0])
    return m

def episodes():
    """finished episodes: dict(file, id, base, instr (CLEAN base-task instruction), axis, success, L)"""
    meta = _meta(); log = {}
    for l in open(BASE + "/episode_log.jsonl"):
        r = json.loads(l); log[r["task_id"]] = r
    out = {}
    for f in sorted(os.listdir(BASE + "/videos")):
        m = re.search(r"task(\d+)_trial(\d+)--success=(True|False)", f)
        i = int(m[1])
        if i not in log: continue
        assert log[i]["success"] == (m[3] == "True")
        out[i] = (dict(file=f, id=i, base=meta[i]["base"], instr=TASKS[meta[i]["base"]], axis=meta[i]["axis"],
                        success=log[i]["success"], L=log[i]["env_steps"]))   # duplicate id (task1500 ran twice): keep the later file
    return list(out.values())

def load_frames(f):
    c = cv2.VideoCapture(f"{BASE}/videos/{f}"); fr = []
    while True:
        ok, im = c.read()
        if not ok: break
        fr.append(Image.fromarray(cv2.cvtColor(im[:, :256], cv2.COLOR_BGR2RGB)))   # agentview = left half
    return fr

def sample_idx(T, step=STEP):
    idx = list(range(0, T, step))
    if idx[-1] != T - 1: idx.append(T - 1)
    return idx

def uniform_idx(T, n):
    """n uniformly spaced frame indices in [0, T-1] (always incl. first & last), or all if T<=n"""
    if T <= n: return list(range(T))
    return sorted({int(round(x)) for x in np.linspace(0, T - 1, n)})

def chunk_sel(eps):
    rng = random.Random(0); sel = []
    for succ in (True, False):
        pool = [e for e in eps if e["success"] == succ]; rng.shuffle(pool); by = {}
        for e in pool: by.setdefault(e["base"], []).append(e)
        pick = []
        while len(pick) < 20 and any(by.values()):
            for t in sorted(by):
                if by[t] and len(pick) < 20: pick.append(by[t].pop())
        sel += pick
    return sel

def lm_T(e, eps, d):
    """length-matched truncation for a failure: random success length of the same base task (draw d)"""
    sl = sorted(x["L"] for x in eps if x["success"] and x["base"] == e["base"])
    if not sl: return None
    return random.Random(10007 * e["id"] + d).choice(sl)

def make_jobs(eps, kinds=("full", "chunk", "lm0", "lm1")):
    J = []
    for k in kinds:
        if k == "full": J += [dict(tag=f"full_{e['id']}", file=e["file"], T=None, kind="full") for e in eps]
        elif k == "chunk": J += [dict(tag=f"chunk_{e['id']}", file=e["file"], T=None, kind="chunk") for e in chunk_sel(eps)]
        elif k.startswith("lm"):
            d = int(k[2:])
            for e in eps:
                if e["success"]: continue
                T = lm_T(e, eps, d)
                if T is not None and T < e["L"]: J.append(dict(tag=f"{k}_{e['id']}", file=e["file"], T=T, kind=k))
    return J
