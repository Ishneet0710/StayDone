"""Shared data access for StayDone on RoboEval (locked protocol LOCKED_PROTOCOL.txt)."""
import json, glob
from pathlib import Path
import numpy as np

R = Path("/mnt/nas/ishneet/qplan/roboeval"); SD = R / "sd"
PI_FAM = ["LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox", "PickSingleBookFromTable", "RotateValve"]
PI_N = {"LiftPot": 200, "LiftTray": 200, "StackTwoBlocks": 400, "StackSingleBookShelf": 800, "CubeHandover": 400, "PackBox": 400,
        "PickSingleBookFromTable": 300, "RotateValve": 400}
RHO_FAM = ["lift_pot", "lift_tray", "pack_box", "pick_single_book_from_table", "rotate_valve", "stack_single_book_shelf", "stack_two_blocks", "cube_handover"]
CFG = {"pi05": dict(data=R / "runs/coll", feats=R / "feats", fams=PI_FAM, N=PI_N, start={"train": 3000000, "val": 3010000, "test": 3020000}),
       "rho": dict(data=R / "rho/runs/coll", feats=R / "rho/feats", fams=RHO_FAM, N={f: 250 for f in RHO_FAM}, start={"train": 5000000, "val": 5010000, "test": 5020000})}


def meta(pol, split):
    """tag -> termination (from the collection's episode jsonl)"""
    c = CFG[pol]; out = {}
    pat = str(c["data"] / split / ("s*/episodes.jsonl" if pol == "pi05" else "episodes_w*.jsonl"))
    for f in glob.glob(pat):
        for l in open(f):
            r = json.loads(l)
            tag = r["cont"]["tag"] if pol == "pi05" else r["tag"]
            out[tag] = r["termination"]
    return out


def episodes(pol, split, need_feats=False):
    """list of dicts: tag, split, fam, task (index), seed, inst, attempt, N, L (logged steps), term, ended_early, succ (uint8[L]), s (first success or None)"""
    c = CFG[pol]; M = meta(pol, split); E = []
    for f in sorted(glob.glob(str(c["data"] / split / "trace" / "*.npz"))):
        tag = Path(f).stem; fam, seed, rep = tag.rsplit("_", 2); seed = int(seed)
        if tag not in M: continue                       # episode not finished / not logged
        if need_feats and not (c["feats"] / split / f"{tag}.npz").exists(): continue
        succ = np.load(f)["succ"].astype(np.uint8); L = len(succ); N = c["N"][fam]
        term = M[tag]; early = term in ("fail", "unhealthy", "error") or L < int(round(1.5 * N))
        s = int(np.argmax(succ)) + 1 if succ.any() else None
        E.append(dict(tag=tag, split=split, fam=fam, task=c["fams"].index(fam), seed=seed, inst=(seed - c["start"][split]) % 100000,
                      attempt=int(rep[1:]), N=N, L=L, term=term, early=early, succ=succ, s=s))
    return E


def pred(e, t):
    """predicate after step t under the fail rule: an attempt that ended early (fail/unhealthy) at L <= t is a failure."""
    if t > e["L"] or (e["early"] and t >= e["L"]): return 0
    return int(e["succ"][t - 1])


def fold(e):
    return None  # set by folds()


def folds(E):
    """5 instance folds per task: sort by seed, fold = rank mod 5 (training pool)."""
    F = {}
    for k in range(8):
        for r, e in enumerate(sorted([e for e in E if e["task"] == k], key=lambda e: e["seed"])): F[e["tag"]] = r % 5
    return F


def oracle_stop(e):
    """first step at which the predicate has held 10 consecutive steps, if <= N (and before an early end); else N"""
    c = 0
    for i in range(min(e["N"], e["L"])):
        c = c + 1 if e["succ"][i] else 0
        if c >= 10:
            if e["early"] and i + 1 >= e["L"]: break
            return i + 1
    return e["N"]


def feats(pol, e):
    z = np.load(CFG[pol]["feats"] / e["split"] / f"{e['tag']}.npz"); return {int(t): i for i, t in enumerate(z["idx"])}, z["feat"]
