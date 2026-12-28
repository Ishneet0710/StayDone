"""Eight-frame clips of finished and unfinished scenes with the arm in two places, for score_robometer_clips.py.

Reads collect_already_done.py output and keeps the runs whose goal was still true after the arm went back to its first
pose. "home" means the arm is at its first pose, "away" that it is where the policy took it.
  still  eight copies of one frame, so the clip holds no motion: undone_home, undone_away, done_away, done_home
  film   eight frames spread over everything seen so far: undone_away, done_away, done_home
done_away against done_home changes the arm only. undone_home against done_home changes the objects only. Needs no GPU.
"""
import argparse
import json
from pathlib import Path

import numpy as np

VIEWS = ("still/undone_home", "still/undone_away", "still/done_away", "still/done_home",
         "film/undone_away", "film/done_away", "film/done_home")


def picks(names):
    """Frame indices of the eight frames of every view. The unfinished "away" frame is halfway through the policy's run."""
    first = [i for i, n in enumerate(names) if n.startswith("first_")]
    middle, near, home = first[(len(first) - 1) // 2], names.index("done_near"), names.index("done_home")
    ends = dict(undone_home=names.index("start"), undone_away=middle, done_away=near, done_home=home)
    history = [names.index("start"), *first, near, home]

    def film(end):
        seen = history[:history.index(end) + 1]
        return [seen[i] for i in np.rint(np.linspace(0, len(seen) - 1, 8)).astype(int)]
    return [[ends[v]] * 8 if kind == "still" else film(ends[v]) for kind, v in (x.split("/") for x in VIEWS)]


def main():
    import cv2

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    kept = 0
    for path in sorted(q for f in args.input for q in f.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata"]))
            if not (meta.get("true_near") and meta.get("true_home")):
                continue
            jpeg, at = d["jpeg"], d["jpeg_offsets"]
            rows = picks(d["frame_names"].tolist())
            image = {i: cv2.cvtColor(cv2.imdecode(jpeg[at[i]:at[i + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                     for i in {i for row in rows for i in row}}
        records = [dict(instruction=meta["instruction"], task=meta["task"], step=k, view=v) for k, v in enumerate(VIEWS)]
        np.savez_compressed(args.output / path.name, records=json.dumps(records),
                            clips=np.stack([np.stack([image[i] for i in row]) for row in rows]))
        kept += 1
    print(f"{kept} runs, {kept * len(VIEWS)} clips")


if __name__ == "__main__":
    main()
