"""Reads train_work_left.py scores. Share of correct answers by arm place. Tasks count equally, intervals resample tasks.

"ranks" is the chance that a finished scene scores above an unfinished one, over all places and with no threshold, so it
is also fair to the untrained model. It is computed inside each test group and averaged.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize_causes import interval

PLACES = ("undone_home", "undone_way", "undone_end", "done_end", "done_lift", "done_half", "done_home", "other_task")


def rank(undone, done):
    a, b = np.array(undone)[:, None], np.array(done)[None]
    return ((b > a) + 0.5 * (b == a)).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out, right = {}, {}
    for mode in ("none", "ordinary", "shuffled"):
        rows = [r for f in sorted(args.input.glob(f"{mode}-?-{args.seed}.json")) for r in json.loads(f.read_text())]
        if not rows:
            continue
        ok = {(r["run"], r["place"]): (r["task"], float((r["score"] > 0) == r["done"])) for r in rows}
        right[mode] = ok
        out[mode] = {}
        for place in PLACES:
            v = [x for (_, q), x in ok.items() if q == place]
            if not v:
                continue
            out[mode][place] = interval(np.array([b for _, b in v]), np.array([a for a, _ in v]), np.random.default_rng(0))
        # The four corners count equally: finished or not, arm at its first pose or where it finishes.
        corners = ("undone_home", "undone_end", "done_end", "done_home")
        runs = sorted({q for q, _ in ok if all((q, c) in ok for c in corners)})
        right[mode, "corners"] = np.array([np.mean([ok[q, c][1] for c in corners]) for q in runs]), np.array([ok[q, corners[0]][0] for q in runs])
        out[mode]["four corners"] = interval(*right[mode, "corners"], np.random.default_rng(0))
        groups = [json.loads(f.read_text()) for f in sorted(args.input.glob(f"{mode}-?-{args.seed}.json"))]
        ranks = {}
        for name, a, b in (("all", PLACES, PLACES), ("arm at first pose", ("undone_home",), ("done_home",)),
                           ("arm misleads", ("undone_end",), ("done_home",)), ("other task", ("other_task",), ("done_home",))):
            pairs = [([r["score"] for r in g if not r["done"] and r["place"] in a], [r["score"] for r in g if r["done"] and r["place"] in b])
                     for g in groups]
            ranks[name] = float(np.mean([rank(*x) for x in pairs if all(x)]))
        out[mode]["ranks"] = ranks
        print(mode, "ranks", {k: round(v, 3) for k, v in ranks.items()})
        print(mode, len(rows), {k: [round(x, 3) for x in v] for k, v in out[mode].items() if k != "ranks"})
    if "ordinary" in out and "shuffled" in out:
        (a, tasks), (b, _) = right["shuffled", "corners"], right["ordinary", "corners"]
        out["shuffled - ordinary, four corners"] = interval(a - b, tasks, np.random.default_rng(0))
        print("shuffled - ordinary", [round(x, 3) for x in out["shuffled - ordinary, four corners"]])
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
