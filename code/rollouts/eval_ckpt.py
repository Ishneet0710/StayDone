"""Evaluate a FastWAM action-expert checkpoint on the 347 held-out instances (1 attempt, seed 42 at every replan,
plain 10-step, init state 0, clean prompt). Standard protocol stops at success; --fixed_horizon runs all 700 steps
and saves the per-step success trace (stay-done check).
  source env_plus.sh; export QPLAN_CLEAN_PROMPT=1
  python scripts/eval_ckpt.py RUN CKPT [--fixed_horizon]      (CKPT = 'none' for the frozen policy)
Writes data/rollouts/RUN/summary.json."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_rounds import Phase, log, per_axis  # noqa: E402
from qplan.episodes import DATA_ROOT, list_episodes, load_episode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("ckpt")
ap.add_argument("--fixed_horizon", action="store_true")
ap.add_argument("--max_gpus", type=int, default=8)
ap.add_argument("--workers_per_gpu", type=int, default=3)
ap.add_argument("--need_mb", type=int, default=16000)
args = ap.parse_args()
args.exp = args.run; args.exclude_gpus = set(); args.max_failures = 40
split = json.loads((DATA_ROOT / "splits/liberoplus_split.json").read_text())
jobs = [f"{r['suite']},{r['task_id']},0" for r in split["heldout"]]
wa = ["--mode", "plain", "--N", "1", "--flow_steps", "10", "--fixed_seed", "42", "--init_state", "zero",
      "--no_text_encoder", "--no_video"] + ([] if args.ckpt == "none" else ["--action_expert_ckpt", args.ckpt])
if args.fixed_horizon:
    wa += ["--fixed_horizon"]
Phase("eval", DATA_ROOT / "rounds" / args.run / "jobs", args.run, jobs, wa, args).drain()
eps = [load_episode(p, images=False)[1] for p in list_episodes(DATA_ROOT / "rollouts" / args.run)]
n = len(eps)
s = dict(run=args.run, ckpt=args.ckpt, fixed_horizon=args.fixed_horizon, n=n,
         success_at_end=sum(e["success_at_end"] for e in eps), success_once=sum(e["success_once"] for e in eps),
         per_axis=per_axis(args.run, split))
(DATA_ROOT / "rollouts" / args.run / "summary.json").write_text(json.dumps(s, indent=1))
log(f"RESULT {args.run}: success_at_end {s['success_at_end']}/{n}, success_once {s['success_once']}/{n}")
