"""Held-out check before the rounds: several execution rows on the same held-out LIBERO-Plus instances, one pass each.

  source env_plus.sh; export QPLAN_CLEAN_PROMPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  nohup python scripts/heldout_eval.py --exp heldout_check --q_ckpt data/q_ckpts/offline/q_final.pt \
      >> /mnt/nas/ishneet/logs/qplan_heldout_check.log 2>&1 &

Rows (all: clean prompt, init state 0, 1 rollout per held-out instance, same candidate seeds across rows, 700-step cap):
  first3   single 3-step FastWAM sample (N=1)
  mean16   uniform average of 16 3-step samples
  qw1      offline-Q softmax(Q/1) weighted average (paper setting)
  argmax   offline-Q Best-of-16
  qw001    offline-Q softmax(Q/0.01)
Row (a), frozen FastWAM 10-step seed-42, is taken from results/liberoplus_clean (same instances, same protocol).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle_rounds import Phase, log, per_axis  # noqa: E402
from qplan.episodes import DATA_ROOT, list_episodes, load_episode  # noqa: E402

ROWS = {
    "first3": dict(mode="first", N=1, lam=1.0, flow_steps=3),
    "mean16": dict(mode="mean", N=16, lam=1.0, flow_steps=3),
    "qw1": dict(mode="qweighted", N=16, lam=1.0, flow_steps=3),
    "argmax": dict(mode="argmax", N=16, lam=1.0, flow_steps=3),
    "qw001": dict(mode="qweighted", N=16, lam=0.01, flow_steps=3),
}


def row_stats(run: str, split: dict) -> dict:
    eps = list_episodes(DATA_ROOT / "rollouts" / run)
    succ, cstd, gdis, qspr, wmax, lat = [], [], [], [], [], []
    for p in eps:
        a, m = load_episode(p, images=False)
        succ.append(m["success"])
        c = a["candidates"].astype(np.float32)
        cstd.append(float(c[..., :6].std(1).mean()))
        gdis.append(float((np.abs(np.sign(c[:, :, :10, 6]).mean(1)) < 1).any(-1).mean()))
        if np.isfinite(a["cand_q"]).all():
            qspr.append(float((a["cand_q"].max(1) - a["cand_q"].min(1)).mean()))
        wmax.append(float(a["weights"].max(1).mean()))
        lat.append(float(np.median(a["lat_sample"] + a["lat_q"])))
    n = len(succ)
    return dict(run=run, n=n, successes=int(sum(succ)), rate=sum(succ) / max(n, 1), per_axis=per_axis(run, split),
                cand_std_xyzrot=float(np.mean(cstd)) if cstd else None,
                cand_grip_disagree_frac=float(np.mean(gdis)) if gdis else None,
                q_spread_mean=float(np.mean(qspr)) if qspr else None, w_max_mean=float(np.mean(wmax)) if wmax else None,
                replan_latency_med_s=float(np.median(lat)) if lat else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="heldout_check")
    ap.add_argument("--q_ckpt", required=True)
    ap.add_argument("--rows", default=",".join(ROWS))
    ap.add_argument("--workers_per_gpu", type=int, default=2)
    ap.add_argument("--need_mb", type=int, default=20000)
    ap.add_argument("--exclude_gpus", default="")
    ap.add_argument("--max_failures", type=int, default=40)
    ap.add_argument("--heldout_limit", type=int, default=0)
    args = ap.parse_args()
    args.exclude_gpus = {int(x) for x in args.exclude_gpus.split(",") if x}
    assert os.environ.get("QPLAN_CLEAN_PROMPT") == "1"
    split = json.loads((DATA_ROOT / "splits/liberoplus_split.json").read_text())
    exp_dir = DATA_ROOT / "rounds" / args.exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    rows = {r: dict(ROWS[r], run=f"{args.exp}_{r}") for r in args.rows.split(",")}
    rows_f = exp_dir / "rows.json"
    rows_f.write_text(json.dumps(rows, indent=1))
    held = split["heldout"][: args.heldout_limit] if args.heldout_limit else split["heldout"]
    jobs = [f"{h['suite']},{h['task_id']},0,{r}" for h in held for r in rows]
    wa = ["--rows", str(rows_f), "--q_ckpt", str(args.q_ckpt), "--init_state", "zero", "--no_video",
          "--no_text_encoder", "--seed_base", "777"]
    Phase("heldout", exp_dir / "jobs", f"{args.exp}_unused", jobs, wa, args, rows=rows).drain()
    base = split["frozen_fastwam_clean"]["heldout"]
    res = {"frozen_fastwam_10step": base}
    for r, R in rows.items():
        res[r] = row_stats(R["run"], split)
    (exp_dir / "results.json").write_text(json.dumps(res, indent=1))
    log(f"frozen FastWAM 10-step (reused): {base['successes']}/{base['n']} = {100*base['rate']:.1f}%")
    for r in rows:
        x = res[r]
        log(f"{r}: {x['successes']}/{x['n']} = {100*x['rate']:.1f}%  cand_std={x['cand_std_xyzrot']:.4f} "
            f"grip_disagree={x['cand_grip_disagree_frac']:.2f} q_spread={x['q_spread_mean']} w_max={x['w_max_mean']:.4f}")
    log("held-out check done")


if __name__ == "__main__":
    main()
