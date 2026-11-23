"""Shared paths / episode index for the current-state verifier (verifier/).
Episode = (policy, set, task_id, trial).  Frame index i in the mp4 = observation after i executed env steps
(verified against the npz image arrays: FastWAM t=4k, pi05 tt=2k, offset 0 minimises pixel error).
first_success_step s = steps executed when env success first fired -> exact first-success observation = video frame s.
Traces: tr[i] = env success after step i+1, so stopping at check t (after observing frame t) scores tr[t-1]."""
import glob, json, re
from pathlib import Path
import numpy as np

Q = Path("/mnt/nas/ishneet/qplan")
R = Q / "data/rollouts"
V = Q / "verifier"
RUNS = {("fastwam", "train"): "fresh_fixedH", ("fastwam", "heldout"): "fastwam_heldout_fixedH",
        ("pi05", "train"): "pi05_fixedH", ("pi05", "heldout"): "pi05_heldout_fixedH",
        ("fastwam", "fresh"): "fastwam_fresh_test", ("pi05", "fresh"): "pi05_fresh_test"}
SPLIT = json.loads((Q / "data/splits/liberoplus_split.json").read_text())
BASE = {r["task_id"]: r["base"] for k in ("train", "heldout") for r in SPLIT[k]}
FRESH = json.loads((V / "fresh_test_split.json").read_text())["fresh_test"] if (V / "fresh_test_split.json").exists() else []
BASE.update({r["task_id"]: r["base"] for r in FRESH})
GRID = list(range(0, 700, 10)) + [699]


def val_instances():
    return set(json.loads((V / "split_val.json").read_text())["val_task_ids"])


def videos(run):
    out = {}
    for f in glob.glob(str(R / run / "videos" / "*.mp4")):
        m = re.search(r"episode=task(\d+)_trial(\d+)--", f)
        if m: out[(int(m.group(1)), int(m.group(2)))] = f
    return out


def npz_path(policy, run, t, k):
    return R / run / "libero_10" / f"task{t}" / f"trial{k:03d}.npz" if policy == "fastwam" else R / run / "ep" / f"task{t}_trial{k}.npz"


def episodes(policy, split):
    """list of dicts: task_id, trial, base, video, success_at_end, success_once, first_success_step (+ trace if stored)."""
    run = RUNS[(policy, split)]
    vids = videos(run)
    lab = json.loads((R / run / "oracle_labels.json").read_text()) if (R / run / "oracle_labels.json").exists() else None
    eps = []
    for (t, k), v in sorted(vids.items()):
        p = npz_path(policy, run, t, k)
        if not p.exists(): continue
        e = dict(policy=policy, split=split, run=run, task_id=t, trial=k, base=BASE[t], video=v, npz=str(p))
        eps.append(e)
    # labels
    if lab is not None:
        bykey = {}
        for key, d in lab.items():
            bykey[(d["task_id"], d["trial"])] = d
        for e in eps:
            d = bykey[(e["task_id"], e["trial"])]
            e.update(success_at_end=bool(d["success_at_end"]), success_once=bool(d["success_once"]),
                     first_success_step=int(d["first_success_step"]))
    return eps


def trace(e):
    """per-step success trace (bool[700]) from the npz (held-out runs) or the action-replay cache (train val eps)."""
    z = np.load(e["npz"], allow_pickle=True)
    for key in ("success_trace", "succ_trace"):
        if key in z.files:
            tr = z[key].astype(bool)
            return np.pad(tr, (0, max(0, 700 - len(tr))), mode="edge")[:700]
    f = V / "traces" / e["run"] / f"task{e['task_id']}_trial{e['trial']}.npy"
    try: return np.load(f) if f.exists() else None
    except Exception: return None
