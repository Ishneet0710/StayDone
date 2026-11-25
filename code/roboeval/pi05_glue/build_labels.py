"""Per-check labels: y[t] = 1 iff the success predicate holds after t env steps (t = 10, 20, ...), i.e. at the observation
the frame shows. Also stores the exact per-step predicate for later stop evaluation. out: feats/<split>_labels.npz
(object arrays keyed by tag order) + feats/<split>_index.json."""
import numpy as np, glob, json, sys
from pathlib import Path
R = Path("/mnt/nas/ishneet/qplan/roboeval")
BUD = {"LiftPot": 10, "LiftTray": 10, "StackTwoBlocks": 20, "StackSingleBookShelf": 40, "CubeHandover": 20, "PackBox": 20, "PickSingleBookFromTable": 15, "RotateValve": 20}
for split in sys.argv[1:]:
    idx = []; ys = []
    for f in sorted(glob.glob(str(R / "feats" / split / "*.npz"))):
        tag = Path(f).stem; fam, seed, rep = tag.rsplit("_", 2)
        t = np.load(f)["idx"].astype(int); s = np.load(R / "runs/coll" / split / "trace" / f"{tag}.npz")["succ"]
        y = s[t - 1].astype(np.uint8)
        first = int(np.argmax(s)) + 1 if s.any() else -1
        idx.append({"tag": tag, "family": fam, "seed": int(seed), "attempt": int(rep[1:]), "N": BUD[fam] * 20, "len": int(len(s)),
                    "first_success": first, "n_frames": int(len(t))})
        ys.append(y)
    np.savez(R / "feats" / f"{split}_labels.npz", tags=np.array([i["tag"] for i in idx]), y=np.array(ys, dtype=object), allow_pickle=True)
    json.dump(idx, open(R / "feats" / f"{split}_index.json", "w"))
    pos = np.concatenate(ys).mean() if ys else 0
    print(split, len(idx), "episodes", int(sum(len(y) for y in ys)), "checks; frac positive", round(float(pos), 3))
