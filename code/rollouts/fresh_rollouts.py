"""Fresh frozen-FastWAM rollouts on the training half, FIXED HORIZON (no stop at the success check, so episode length
carries no label), standard protocol otherwise: clean prompt, init state 0, plain 10-step sampling, noise seed 42+trial
at every replan (trial 0 = the baseline's own protocol), 3 trials per training instance. Records observations every 4
steps (both cameras, 224 crops), all executed actions, per-episode mp4 (eval format; agentview = left half), and the
oracle labels success_at_end / success_once / first_success_step (never used by label-free rows).

  source env_plus.sh; export QPLAN_CLEAN_PROMPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  nohup python scripts/fresh_rollouts.py >> /mnt/nas/ishneet/logs/aoft_fresh_rollouts.log 2>&1 &
Output: data/rollouts/fresh_fixedH/   (resumable)
"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle_rounds import Phase, log  # noqa: E402
from qplan.episodes import DATA_ROOT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="fresh_fixedH")
ap.add_argument("--trials", type=int, default=3)
ap.add_argument("--split", default="train", choices=["train", "heldout"])
ap.add_argument("--max_gpus", type=int, default=6)
ap.add_argument("--workers_per_gpu", type=int, default=3)
ap.add_argument("--need_mb", type=int, default=16000)
ap.add_argument("--exclude_gpus", default="")
ap.add_argument("--max_failures", type=int, default=40)
args = ap.parse_args()
args.exclude_gpus = {int(x) for x in args.exclude_gpus.split(",") if x}
args.exp = args.run
assert os.environ.get("QPLAN_CLEAN_PROMPT") == "1"
split = json.loads((DATA_ROOT / "splits/liberoplus_split.json").read_text())
jobs = [f"{r['suite']},{r['task_id']},{k}" for k in range(args.trials) for r in split[args.split]]
wa = ["--mode", "plain", "--N", "1", "--flow_steps", "10", "--seed_per_trial", "--fixed_horizon", "--obs_stride", "4",
      "--init_state", "zero", "--no_text_encoder"]
exp_dir = DATA_ROOT / "rounds" / args.run
log(f"fresh fixed-horizon rollouts: {len(jobs)} jobs, max {args.max_gpus} GPUs x {args.workers_per_gpu} workers")
Phase("fresh", exp_dir / "jobs", args.run, jobs, wa, args).drain()
log("fresh rollouts done")
