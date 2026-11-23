"""Orchestrate oracle-success-bit Q self-improvement rounds on the clean LIBERO-Plus train half, with held-out evals.

  source /mnt/nas/ishneet/qplan/env_plus.sh; export QPLAN_CLEAN_PROMPT=1
  nohup python scripts/oracle_rounds.py --exp oracle --init_q data/q_ckpts/offline/q_final.pt \
      >> /mnt/nas/ishneet/logs/qplan_oracle_rounds.log 2>&1 &

Round r (1..R): (a) 100 episodes per LIBERO-10 base task on train-half instances (init state 0, Q-weighted N=16,
3 flow steps, Q from round r-1), (b) DINOv2 features of the new episodes, (c) 200 Q-only steps (AdamW 3e-4, half
demos / half all-train-rollouts-so-far, warm start incl. EMA target and optimizer) -> Q_r, (d) if r in --eval_rounds:
held-out half, 1 episode per instance (init state 0), Q-weighted N=16 with Q_r. Round 0 eval = offline Q.
Rollout workers are separate processes pulling jobs from a queue; every GPU with < --free_mb used is picked up when it
becomes free (re-checked every 30 s), --workers_per_gpu processes each. Fully resumable (phases are skipped when their
outputs exist; queue jobs whose episode file exists count as done). Stops (exit 2) on a guard failure.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qplan.episodes import DATA_ROOT, list_episodes, load_episode  # noqa: E402

PY = sys.executable
LOGS = Path("/mnt/nas/ishneet/logs")


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def gpu_mem_free() -> dict[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return {int(a): int(b) for a, b in (l.split(",") for l in out.strip().splitlines())}


def gpu_mem_used() -> dict[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return {int(a): int(b) for a, b in (l.split(",") for l in out.strip().splitlines())}


class Phase:
    """A queue of (suite, task_id, trial) rollout jobs + the worker pool that drains it."""

    def __init__(self, name, job_dir: Path, run: str, jobs: list[str], worker_args: list[str], args,
                 rows: dict | None = None):
        self.name, self.job_dir, self.run, self.args = name, job_dir, run, args
        self.rows = rows or {}
        self.worker_args = worker_args
        (job_dir / "pending").mkdir(parents=True, exist_ok=True)
        (job_dir / "running").mkdir(exist_ok=True)
        (job_dir / "done").mkdir(exist_ok=True)
        marker = job_dir / "created"
        if not marker.exists():
            for j in jobs:
                (job_dir / "pending" / j).touch()
            marker.write_text(json.dumps({"n": len(jobs)}))
        self.n_jobs = json.loads(marker.read_text())["n"]

    def ep_file(self, job):
        parts = job.split(",")
        s, t, k = parts[:3]
        run = self.rows[parts[3]]["run"] if len(parts) > 3 else self.run
        return DATA_ROOT / "rollouts" / run / s / f"task{t}" / f"trial{int(k):03d}.npz"

    def requeue_orphans(self, live_tags: set[str]):
        host = os.uname().nodename
        for f in (self.job_dir / "running").iterdir():
            job, _, tag = f.name.partition("@")
            if tag in live_tags:
                continue
            h, _, pid = tag.rpartition(".")
            if h == host and pid.isdigit() and Path(f"/proc/{pid}").exists():
                continue   # claimed by a live worker of another (e.g. earlier) driver: leave it alone
            if self.ep_file(job).exists():
                os.replace(f, self.job_dir / "done" / job)
            else:
                os.replace(f, self.job_dir / "pending" / job)
                log(f"{self.name}: requeued orphan job {job}")

    def drain(self):
        host = os.uname().nodename
        procs: dict[int, tuple[subprocess.Popen, int]] = {}  # pid -> (proc, gpu)
        failures = 0
        last_spawn: dict[int, float] = {}
        backoff: dict[int, float] = {}
        while True:
            for pid, (p, g) in list(procs.items()):
                rc = p.poll()
                if rc is not None:
                    del procs[pid]
                    if rc != 0:
                        failures += 1
                        backoff[g] = time.time() + 600
                        log(f"{self.name}: worker pid {pid} on GPU {g} exited rc={rc} (failures={failures})")
            self.requeue_orphans({f"{host}.{pid}" for pid in procs})
            n_pend = len(os.listdir(self.job_dir / "pending"))
            n_done = len(os.listdir(self.job_dir / "done"))
            if failures > self.args.max_failures:
                for p, _ in procs.values():
                    p.terminate()
                raise RuntimeError(f"{self.name}: too many worker failures ({failures})")
            if n_pend == 0 and not procs:
                if len(os.listdir(self.job_dir / "running")) == 0:
                    log(f"{self.name}: complete ({n_done}/{self.n_jobs} jobs done)")
                    return
            if n_pend > 0:
                free = gpu_mem_free()
                ours = {}
                for p, g in procs.values():
                    ours[g] = ours.get(g, 0) + 1
                now = time.time()
                for g, mb in sorted(free.items()):
                    if g in self.args.exclude_gpus:
                        continue
                    if ours.get(g, 0) >= self.args.workers_per_gpu:
                        continue
                    if g not in ours and len(ours) >= getattr(self.args, "max_gpus", 99):
                        continue
                    if now - last_spawn.get(g, 0) < 150 or now < backoff.get(g, 0):
                        continue  # let the previous worker on g allocate first / back off after an OOM
                    if mb < self.args.need_mb:
                        continue
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                    lf = open(LOGS / f"qplan_{self.args.exp}_{self.name}_gpu{g}.log", "a")
                    p = subprocess.Popen([PY, str(CODE / "scripts/rollout.py"), "--run", self.run,
                                          "--job_dir", str(self.job_dir)] + self.worker_args,
                                         env=env, stdout=lf, stderr=subprocess.STDOUT)
                    procs[p.pid] = (p, g)
                    ours[g] = ours.get(g, 0) + 1
                    last_spawn[g] = now
                    log(f"{self.name}: started worker pid {p.pid} on GPU {g} ({mb} MB free before)")
            time.sleep(30 if procs else 60)
            if int(time.time()) % 600 < 30:
                log(f"{self.name}: {n_done}/{self.n_jobs} done, {n_pend} pending, {len(procs)} workers")


def run_cmd(cmd: list[str], logfile: Path, gpu: int):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    with open(logfile, "a") as lf:
        rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"command failed rc={rc}: {' '.join(cmd)} (log {logfile})")


def wait_free_gpu(args, need_mb: int = 12000) -> int:
    """GPU with the most free memory, once some GPU has >= need_mb free (Q training ~6 GB, DINO encode ~3 GB)."""
    while True:
        free = {g: mb for g, mb in gpu_mem_free().items() if g not in args.exclude_gpus}
        g = max(free, key=free.get)
        if free[g] >= need_mb:
            return g
        time.sleep(60)


def summarize(run: str) -> dict:
    eps = [load_episode(p, images=False)[1] for p in list_episodes(DATA_ROOT / "rollouts" / run)]
    n = len(eps)
    s = sum(e["success"] for e in eps)
    return dict(run=run, n=n, successes=s, rate=s / max(n, 1))


def per_axis(run: str, split: dict) -> dict:
    axis = {r["task_id"]: r["axis"] for r in split["train"] + split["heldout"]}
    out = {}
    for p in list_episodes(DATA_ROOT / "rollouts" / run):
        m = load_episode(p, images=False)[1]
        a = axis.get(m["task_id"], "?")
        out.setdefault(a, [0, 0])
        out[a][0] += int(m["success"]); out[a][1] += 1
    return {a: f"{s}/{n}" for a, (s, n) in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="oracle")
    ap.add_argument("--init_q", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--eval_rounds", default="1,3,5", help="round 0 (offline Q) comes from heldout_eval.py")
    ap.add_argument("--eps_per_base", type=int, default=100)
    ap.add_argument("--q_steps", type=int, default=200)
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--mode", default="qweighted", choices=["qweighted", "argmax"], help="selection for train rollouts and evals")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--flow_steps", type=int, default=3)
    ap.add_argument("--reward", default="oracle")
    ap.add_argument("--workers_per_gpu", type=int, default=2, help="max rollout workers per GPU")
    ap.add_argument("--need_mb", type=int, default=20000, help="free MB required on a GPU before starting a worker")
    ap.add_argument("--exclude_gpus", default="")
    ap.add_argument("--max_failures", type=int, default=40)
    ap.add_argument("--min_train_rate", type=float, default=0.40,
                    help="guard: stop if a round's train-rollout success falls below this")
    ap.add_argument("--heldout_limit", type=int, default=0, help="debug: evaluate only the first k held-out instances")
    ap.add_argument("--controls", default="", help="extra held-out evals after round 1, e.g. 'mean,first'")
    args = ap.parse_args()
    args.exclude_gpus = {int(x) for x in args.exclude_gpus.split(",") if x}
    assert os.environ.get("QPLAN_CLEAN_PROMPT") == "1", "export QPLAN_CLEAN_PROMPT=1 (clean prompts = main protocol)"
    from libero.libero import benchmark
    assert "LIBERO-plus" in benchmark.__file__, "source env_plus.sh first"
    split = json.loads((DATA_ROOT / "splits/liberoplus_split.json").read_text())
    exp_dir = DATA_ROOT / "rounds" / args.exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    results_f = exp_dir / "results.json"
    results = json.loads(results_f.read_text()) if results_f.exists() else {
        "frozen_fastwam_heldout": split["frozen_fastwam_clean"]["heldout"],
        "frozen_fastwam_train": split["frozen_fastwam_clean"]["train"], "rounds": {}}
    eval_rounds = {int(x) for x in args.eval_rounds.split(",") if x}
    common = ["--N", str(args.N), "--flow_steps", str(args.flow_steps), "--init_state", "zero", "--no_video",
              "--no_text_encoder", "--lam", str(args.lam)]
    heldout_jobs = [f"{r['suite']},{r['task_id']},0" for r in split["heldout"]]
    if args.heldout_limit:
        heldout_jobs = heldout_jobs[: args.heldout_limit]

    def ckpt(r):
        return Path(args.init_q) if r == 0 else DATA_ROOT / "q_ckpts" / f"{args.exp}_r{r}" / "q_final.pt"

    def do_eval(r, mode=None, tag=None):
        mode = mode or args.mode
        tag = tag or f"eval_r{r}"
        run = f"{args.exp}_{tag}"
        key = f"{tag}"
        if key in results["rounds"]:
            return
        wa = common + ["--mode", mode] + (["--q_ckpt", str(ckpt(r))] if mode in ("qweighted", "argmax") else [])
        if mode == "first":
            wa = ["--N", "1", "--flow_steps", str(args.flow_steps), "--init_state", "zero", "--no_video",
                  "--no_text_encoder", "--mode", "first"]
        Phase(tag, exp_dir / "jobs" / tag, run, heldout_jobs, wa + ["--seed_base", "777"], args).drain()
        s = summarize(run)
        s["per_axis"] = per_axis(run, split)
        results["rounds"][key] = s
        results_f.write_text(json.dumps(results, indent=1))
        log(f"HELD-OUT {tag} ({mode}): {s['successes']}/{s['n']} = {100*s['rate']:.1f}%  "
            f"(frozen FastWAM {100*results['frozen_fastwam_heldout']['rate']:.1f}%)  per-axis {s['per_axis']}")

    if 0 in eval_rounds:
        do_eval(0)
    train_runs = []
    for r in range(1, args.rounds + 1):
        run = f"{args.exp}_train_r{r}"
        train_runs.append(run)
        if not ckpt(r).exists():
            rng = random.Random(1000 + r)
            jobs = []
            for b in range(10):
                inst = sorted([x for x in split["train"] if x["base"] == b], key=lambda x: x["task_id"])
                rng.shuffle(inst)
                for k in range(args.eps_per_base):
                    x = inst[k % len(inst)]
                    jobs.append(f"{x['suite']},{x['task_id']},{1000 * r + k // len(inst)}")
            Phase(f"train_r{r}", exp_dir / "jobs" / f"train_r{r}", run, jobs,
                  common + ["--mode", args.mode, "--q_ckpt", str(ckpt(r - 1)), "--seed_base", str(20261121 + r)],
                  args).drain()
            s = summarize(run)
            results["rounds"][f"train_r{r}"] = s
            results_f.write_text(json.dumps(results, indent=1))
            log(f"TRAIN rollouts r{r}: {s['successes']}/{s['n']} = {100*s['rate']:.1f}% "
                f"(frozen FastWAM on train instances {100*results['frozen_fastwam_train']['rate']:.1f}%)")
            if s["rate"] < args.min_train_rate:
                log(f"GUARD: train-rollout success {s['rate']:.3f} < {args.min_train_rate}; stopping")
                sys.exit(2)
            g = wait_free_gpu(args)
            log(f"encoding features for {run} on GPU {g}")
            run_cmd([PY, str(CODE / "scripts/encode_features.py"), str(DATA_ROOT / "rollouts" / run)],
                    LOGS / f"qplan_{args.exp}_encode.log", g)
            g = wait_free_gpu(args)
            log(f"Q update r{r} ({args.q_steps} steps) on GPU {g}")
            run_cmd([PY, str(CODE / "scripts/train_q.py"), "--out", str(ckpt(r).parent), "--init", str(ckpt(r - 1)),
                     "--steps", str(args.q_steps), "--eval_every", str(args.q_steps), "--reward", args.reward,
                     "--rollouts"] + [str(DATA_ROOT / "rollouts" / x) for x in train_runs],
                    LOGS / f"qplan_{args.exp}_train.log", g)
            summ = json.loads((ckpt(r).parent / "summary.json").read_text())
            fin = summ["final"]
            results["rounds"][f"q_r{r}"] = fin
            results_f.write_text(json.dumps(results, indent=1))
            log(f"Q r{r} diagnostics: {json.dumps(fin)}")
            if not fin["val_demo"]["finite"]:
                log("GUARD: non-finite Q; stopping"); sys.exit(2)
        if r in eval_rounds:
            do_eval(r)
        if r == 1 and args.controls:
            for c in args.controls.split(","):
                do_eval(1, mode=c, tag=f"control_{c}")
    log("all rounds done")


if __name__ == "__main__":
    main()
