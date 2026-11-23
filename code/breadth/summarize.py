"""Summary table for the no-break LIBERO breadth experiment.
  python summarize.py [--results DIR] [--policies a,b] [--stable 25] [--caps libero_spatial=400,libero_object=400,libero_goal=400,libero_10=700] [--csv out.csv]
Per policy x suite (episodes counted = JSONs found):
  reached@cap   success at any step <= cap  (= standard harness score)      at@cap   success at step cap
  gap           reached-at (episodes that were successful and then undone / not holding)
  reached@cap+200, at@cap+200
  stable_undo@cap      success held >= S consecutive steps within the first cap steps, then false at step cap
  stable_undo@cap+200  same within cap+200, false at the last step
Rates are in %, n = episodes."""
import argparse, glob, json, os
from pathlib import Path
import numpy as np

CAPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def has_run(x, S):
    run = 0
    for v in x:
        run = run + 1 if v else 0
        if run >= S:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/mnt/nas/ishneet/qplan/breadth/results")
    ap.add_argument("--policies", default="")
    ap.add_argument("--stable", type=int, default=25)
    ap.add_argument("--extra", type=int, default=200)
    ap.add_argument("--caps", default="", help="override caps, e.g. libero_spatial=400,...")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    caps = dict(CAPS)
    for kv in filter(None, a.caps.split(",")):
        k, v = kv.split("="); caps[k] = int(v)
    root = Path(a.results)
    pols = a.policies.split(",") if a.policies else sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("oft_"))
    rows = []
    for p in pols:
        for s in CAPS:
            fs = sorted(glob.glob(str(root / p / s / "task*_trial*.json")))
            if not fs:
                continue
            R = []
            for f in fs:
                tr = np.asarray(json.load(open(f))["success_trace"], bool)
                c, e = caps[s], caps[s] + a.extra
                if len(tr) < e:
                    continue
                R.append((tr[:c].any(), tr[c - 1], tr[:e].any(), tr[e - 1], has_run(tr[:c], a.stable) and not tr[c - 1],
                          has_run(tr[:e], a.stable) and not tr[e - 1]))
            if not R:
                continue
            R = np.asarray(R); n = len(R); m = R.mean(0) * 100
            rows.append((p, s, n, m[0], m[1], m[0] - m[1], m[2], m[3], m[2] - m[3], int(R[:, 4].sum()), int(R[:, 5].sum())))
    hdr = ["policy", "suite", "n", "reached@cap", "at@cap", "gap", "reached@cap+200", "at@cap+200", "gap+200", "stable_undo@cap", "stable_undo@cap+200"]
    print(" | ".join(hdr))
    for r in rows:
        print(f"{r[0]} | {r[1]} | {r[2]} | " + " | ".join(f"{x:.1f}" for x in r[3:9]) + f" | {r[9]} | {r[10]}")
    for p in pols:   # pooled over suites (episode-weighted)
        rr = [r for r in rows if r[0] == p]
        if rr:
            n = sum(r[2] for r in rr); w = lambda i: sum(r[i] * r[2] for r in rr) / n
            print(f"{p} | ALL | {n} | " + " | ".join(f"{w(i):.1f}" for i in range(3, 9)) + f" | {sum(r[9] for r in rr)} | {sum(r[10] for r in rr)}")
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(hdr); w.writerows(rows)


if __name__ == "__main__":
    main()
