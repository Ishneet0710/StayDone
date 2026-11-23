"""Rollout recorder for LIBERO / LIBERO-Plus with N-candidate FastWAM sampling and Q-based execution.

  source /mnt/nas/ishneet/qplan/env_plus.sh   # (or env.sh for plain LIBERO); add QPLAN_CLEAN_PROMPT=1 for clean prompts
  CUDA_VISIBLE_DEVICES=4 python /mnt/nas/ishneet/qplan/qplan_code/scripts/rollout.py \
      --run smoke_qw --tasks libero_10:1109,libero_10:1939 --num_trials 3 \
      --mode qweighted --N 16 --flow_steps 3 --q_ckpt /mnt/nas/ishneet/qplan/data/q_ckpts/<name>/q_final.pt

Per replan it stores both cameras (224x224, exactly the per-camera crops FastWAM sees), proprio, t, the N candidate
chunks (env space) + their seeds + Q values + execution weights, the executed chunk and latencies; per episode the
executed actions, success and env steps. One compressed npz per episode:
  data/rollouts/<run>/<suite>/task<id>/trial<k>.npz ; index: data/rollouts/<run>/episodes.jsonl ; videos in videos/.
Resumable (existing episode files are skipped). Shard with --shard i --num_shards n.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qplan.episodes import DATA_ROOT, center_crop_resize, pad_chunk, save_episode
from qplan.selection import MODES, NEEDS_Q, combine, weights_for


def parse_tasks(args) -> list[tuple[str, int]]:
    tasks = []
    if args.task_file:
        for line in Path(args.task_file).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                s, i = line.split(",")[:2]
                tasks.append((s, int(i)))
    if args.tasks:
        for item in args.tasks.split(","):
            s, i = item.split(":")
            tasks.append((s, int(i)))
    return tasks


def job_name(suite, task_id, trial, row=None) -> str:
    return f"{suite},{task_id},{trial}" + (f",{row}" if row else "")


def queue_jobs(job_dir: Path):
    """Claim jobs from <job_dir>/pending by atomic rename into running/ (safe across worker processes).
    Jobs are claimed in sorted order, so a worker tends to stay on one task (env reuse)."""
    pend, run = job_dir / "pending", job_dir / "running"
    run.mkdir(parents=True, exist_ok=True)
    tag = f"{os.uname().nodename}.{os.getpid()}"
    while True:
        names = sorted(os.listdir(pend))
        if not names:
            return
        claimed = None
        for name in names:
            try:
                os.rename(pend / name, run / f"{name}@{tag}")
                claimed = name
                break
            except (FileNotFoundError, OSError):
                continue
        if claimed is None:
            continue
        parts = claimed.split(",")
        yield parts[0], int(parts[1]), int(parts[2]), (parts[3] if len(parts) > 3 else None)


def queue_done(job_dir: Path, suite, task_id, trial, row=None):
    name = job_name(suite, task_id, trial, row)
    (job_dir / "done").mkdir(parents=True, exist_ok=True)
    tag = f"{os.uname().nodename}.{os.getpid()}"
    src = job_dir / "running" / f"{name}@{tag}"
    try:
        os.rename(src, job_dir / "done" / name)
    except FileNotFoundError:
        (job_dir / "done" / name).touch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out_root", default=str(DATA_ROOT / "rollouts"))
    ap.add_argument("--tasks", default="", help="suite:id,suite:id")
    ap.add_argument("--task_file", default="")
    ap.add_argument("--num_trials", type=int, default=1)
    ap.add_argument("--trial_offset", type=int, default=0, help="first init-state index")
    ap.add_argument("--mode", choices=MODES, default="qweighted")
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--flow_steps", type=int, default=3, help="paper: 3 for candidates; FastWAM default 10")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--q_ckpt", default="")
    ap.add_argument("--q_which", default="online", choices=["online", "target"])
    ap.add_argument("--fixed_seed", type=int, default=None, help="same noise seed at every replan (baseline: 42)")
    ap.add_argument("--seed_base", type=int, default=20261121)
    ap.add_argument("--max_steps", type=int, default=0, help="0 = repo default (libero_10: 700)")
    ap.add_argument("--replan_steps", type=int, default=10)
    ap.add_argument("--compile", action="store_true", help="torch.compile the batched denoiser")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--fixed_horizon", action="store_true", help="do not stop at the success check (no label leak via length)")
    ap.add_argument("--obs_stride", type=int, default=0, help="record observations every K env steps (records = obs, not replans)")
    ap.add_argument("--seed_per_trial", action="store_true", help="noise seed 42+trial at every replan (trial 0 = baseline protocol)")
    ap.add_argument("--action_expert_ckpt", default="", help="action expert weights from scripts/aoft_train.py")
    ap.add_argument("--no_text_encoder", action="store_true",
                    help="do not load umt5-xxl (saves ~11 GB); prompts must be precomputed (scripts/precompute_prompts.py)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--init_state", choices=["trial", "zero"], default="trial",
                    help="zero = always init state 0 (LIBERO-Plus protocol; episodes differ only by policy noise)")
    ap.add_argument("--rows", default="", help="json file {row: {run, mode, N, lam, flow_steps}}; queue jobs "
                    "'suite,task,trial,row' then use that row's settings (one worker serves several eval rows)")
    ap.add_argument("--job_dir", default="", help="claim (suite,task,trial) jobs from <job_dir>/pending (queue mode)")
    args = ap.parse_args()
    if args.mode == "plain" and args.N != 1:
        raise SystemExit("--mode plain requires --N 1")
    rows = json.loads(Path(args.rows).read_text()) if args.rows else {}
    for r in rows.values():
        if r["mode"] in NEEDS_Q and not args.q_ckpt:
            raise SystemExit(f"row {r} needs --q_ckpt")
    if args.mode in NEEDS_Q and not args.q_ckpt and not rows:
        raise SystemExit(f"--mode {args.mode} needs --q_ckpt")

    from qplan.policy import instruction_for, load_policy, to_env_space
    from qplan.features import TextCache, umt5_encode_fn
    from qplan.sampler import CandidateSampler
    E, cfg, model, processor, H, input_w, input_h = load_policy(text_encoder=not args.no_text_encoder)
    enc_fn = None if args.no_text_encoder else umt5_encode_fn(model)
    if args.action_expert_ckpt:   # reward-filtered fine-tuned action expert (scripts/aoft_train.py)
        model.action_expert.load_state_dict(torch.load(args.action_expert_ckpt, map_location="cpu")["action_expert"])
        print(f"loaded fine-tuned action expert {args.action_expert_ckpt}", flush=True)
    import libero
    from libero.libero import benchmark
    from experiments.libero.libero_utils import (LIBERO_ENV_RESOLUTION, get_libero_dummy_action, get_libero_env,
                                                 get_libero_image, save_rollout_video)
    bench_name = "libero_plus" if "LIBERO-plus" in benchmark.__file__ else "libero"
    sampler = CandidateSampler(model, compile_denoise=args.compile)
    text_cache = TextCache()   # always cache the instruction's umt5 tokens (the Q trainer needs them)
    scorer = None
    if args.q_ckpt:
        from qplan.qscorer import QScorer
        scorer = QScorer(args.q_ckpt, text_encode_fn=enc_fn, which=args.q_which)

    run_dir = Path(args.out_root) / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"args_shard{args.shard}.json").write_text(json.dumps(vars(args) | {
        "benchmark": bench_name, "clean_prompt": os.environ.get("QPLAN_CLEAN_PROMPT") == "1",
        "ckpt": str(cfg.ckpt), "sigma_shift": float(cfg.EVALUATION.sigma_shift)}, indent=1))
    video_dir = run_dir / "videos"
    video_dir.mkdir(exist_ok=True)

    if args.job_dir:
        jobs = queue_jobs(Path(args.job_dir))
    else:
        jobs = [(s, i, k, None) for (s, i) in parse_tasks(args)
                for k in range(args.trial_offset, args.trial_offset + args.num_trials)]
        jobs = jobs[args.shard::args.num_shards]
    wait = int(cfg.EVALUATION.num_steps_wait)
    sigma_shift = float(cfg.EVALUATION.sigma_shift)
    suites = {}
    current = None
    env = None
    default_row = dict(run=args.run, mode=args.mode, N=args.N, lam=args.lam, flow_steps=args.flow_steps)
    for suite, task_id, trial, row in jobs:
        R = dict(default_row, **rows[row]) if row else default_row
        mode, N, lam, flow_steps = R["mode"], int(R["N"]), float(R["lam"]), int(R["flow_steps"])
        run_name = R["run"]
        run_dir = Path(args.out_root) / run_name
        ep_path = run_dir / suite / f"task{task_id}" / f"trial{trial:03d}.npz"
        if ep_path.exists():
            print(f"skip existing {ep_path}")
            if args.job_dir:
                queue_done(Path(args.job_dir), suite, task_id, trial, row)
            continue
        if suite not in suites:
            suites[suite] = benchmark.get_benchmark_dict()[suite]()
        if current != (suite, task_id):
            if env is not None:
                env.close()
            task = suites[suite].get_task(task_id)
            init_states = list(suites[suite].get_task_init_states(task_id))
            env, instruction = get_libero_env(task, LIBERO_ENV_RESOLUTION, cfg.get("seed"))
            current = (suite, task_id)
        max_steps = args.max_steps or E._get_max_steps(suite)
        prompt = E.DEFAULT_PROMPT.format(task=instruction)
        assert instruction == instruction_for(task), (instruction, instruction_for(task))
        text_cache.get(instruction, enc_fn)

        env.reset()
        init_idx = 0 if args.init_state == "zero" else trial % len(init_states)
        obs = env.set_init_state(init_states[init_idx])
        for _ in range(wait):
            obs, _, done, _ = env.step(get_libero_dummy_action())
        rec = {k: [] for k in ("img_primary", "img_wrist", "proprio", "t", "chunk", "candidates", "seeds",
                               "cand_q", "weights", "lat_sample", "lat_q")}
        exec_actions, replay, pending = [], [], []
        obs_rec = {k: [] for k in ("t", "img_primary", "img_wrist", "proprio")}   # --obs_stride mode
        done, t, j = False, 0, 0
        first_success = -1
        success_trace = []          # env success check after every executed step
        t_ep = time.time()
        while t < max_steps:
            imgs = get_libero_image(obs)
            if args.obs_stride and t % args.obs_stride == 0:
                obs_rec["t"].append(t); obs_rec["proprio"].append(E._extract_sim_state(obs))
                obs_rec["img_primary"].append(center_crop_resize(imgs["image"]))
                obs_rec["img_wrist"].append(center_crop_resize(imgs["wrist_image"]))
            if not pending:
                image, proprio_norm, _ = E._obs_to_model_input(obs, cfg=cfg, processor=processor, width=input_w,
                                                               height=input_h, device="cuda", dtype=model.torch_dtype)
                if args.seed_per_trial:      # same noise at every replan (like the baseline), seed 42 + trial
                    seeds = [42 + trial + 1000 * i for i in range(N)]
                elif args.fixed_seed is not None:
                    seeds = [args.fixed_seed + i for i in range(N)]
                else:
                    rng = np.random.default_rng([args.seed_base, task_id, trial, j])
                    seeds = rng.integers(0, 2**31 - 1, size=N).tolist()
                torch.cuda.synchronize(); t0 = time.time()
                cands_norm = sampler.sample(prompt, image, proprio_norm, H, seeds, flow_steps, sigma_shift)
                cands = to_env_space(E, cands_norm, processor)                        # [N,H,7]
                torch.cuda.synchronize(); t1 = time.time()
                p224 = center_crop_resize(imgs["image"]); w224 = center_crop_resize(imgs["wrist_image"])
                q = np.full(N, np.nan, dtype=np.float32)
                if scorer is not None and (mode in NEEDS_Q or not rows):
                    q = scorer.score(p224, w224, instruction, cands).astype(np.float32)
                torch.cuda.synchronize(); t2 = time.time()
                w = weights_for(mode, q, N, lam)
                chunk = combine(cands, w, bool(cfg.EVALUATION.binarize_gripper))
                for k, v in (("img_primary", p224), ("img_wrist", w224), ("proprio", E._extract_sim_state(obs)),
                             ("t", t), ("chunk", chunk), ("candidates", cands.astype(np.float16)),
                             ("seeds", np.asarray(seeds, np.int64)), ("cand_q", q), ("weights", w.astype(np.float32)),
                             ("lat_sample", t1 - t0), ("lat_q", t2 - t1)):
                    rec[k].append(v)
                pending = chunk[: args.replan_steps].tolist()
                j += 1
            replay.append(imgs)
            a = pending.pop(0)
            obs, _, done, _ = env.step(a)
            exec_actions.append(a)
            success_trace.append(bool(done))
            t += 1
            if done and first_success < 0:
                first_success = t            # env steps executed when the success check first fired
            if done and not args.fixed_horizon:
                break
        T = len(exec_actions)
        success_at_end = bool(done)
        arrays = {k: np.asarray(v) for k, v in rec.items()}
        arrays["t"] = arrays["t"].astype(np.int32)
        arrays["proprio"] = arrays["proprio"].astype(np.float32)
        arrays["lat_sample"] = arrays["lat_sample"].astype(np.float32)
        arrays["lat_q"] = arrays["lat_q"].astype(np.float32)
        arrays["actions_exec"] = np.asarray(exec_actions, np.float32)
        arrays["success_trace"] = np.asarray(success_trace, bool)
        if args.obs_stride:
            # records = observations every obs_stride steps; replan-level data kept under rp_* (images dropped)
            rp = {f"rp_{k}": v for k, v in arrays.items()
                  if k not in ("img_primary", "img_wrist", "proprio", "actions_exec", "success_trace")}
            arrays = {"actions_exec": arrays["actions_exec"], "success_trace": arrays["success_trace"], **rp,
                      "t": np.asarray(obs_rec["t"], np.int32), "img_primary": np.stack(obs_rec["img_primary"]),
                      "img_wrist": np.stack(obs_rec["img_wrist"]),
                      "proprio": np.asarray(obs_rec["proprio"], np.float32)}
            arrays["chunk"] = np.stack([pad_chunk(arrays["actions_exec"], int(tt), H) for tt in arrays["t"]])
        P = "rp_" if args.obs_stride else ""
        meta = dict(source="rollout", benchmark=bench_name, run=run_name, row=row, suite=suite, task_id=task_id, trial=trial,
                    instruction=instruction, success=success_at_end, success_at_end=success_at_end,
                    success_once=first_success > 0, first_success_step=first_success,
                    fixed_horizon=bool(args.fixed_horizon), obs_stride=args.obs_stride, seed_per_trial=bool(args.seed_per_trial),
                    T=T, J=len(arrays["t"]), n_replans=j, H=H, stride=args.obs_stride or args.replan_steps,
                    replan_steps=args.replan_steps,
                    max_steps=max_steps, mode=mode, N=N, init_idx=init_idx, flow_steps=flow_steps, lam=lam,
                    q_ckpt=args.q_ckpt, fixed_seed=args.fixed_seed, action_expert_ckpt=args.action_expert_ckpt,
                    clean_prompt=os.environ.get("QPLAN_CLEAN_PROMPT") == "1", wall_s=time.time() - t_ep)
        save_episode(ep_path, arrays, meta)
        if not args.no_video:
            (run_dir / "videos").mkdir(parents=True, exist_ok=True)
            save_rollout_video(str(run_dir / "videos"), replay, f"task{task_id}_trial{trial}", success=success_at_end,
                               task_description=instruction)
        summ = dict(meta, key=str(ep_path.relative_to(DATA_ROOT)),
                    lat_sample_med=float(np.median(arrays[P + "lat_sample"][1:] if j > 1 else arrays[P + "lat_sample"])),
                    lat_q_med=float(np.median(arrays[P + "lat_q"][1:] if j > 1 else arrays[P + "lat_q"])),
                    lat_first=float(arrays[P + "lat_sample"][0] + arrays[P + "lat_q"][0]),
                    q_mean=float(np.nanmean(arrays[P + "cand_q"])) if np.isfinite(arrays[P + "cand_q"]).all() else None,
                    q_spread_mean=float(np.mean(arrays[P + "cand_q"].max(1) - arrays[P + "cand_q"].min(1)))
                    if np.isfinite(arrays[P + "cand_q"]).all() else None,
                    cand_std_mean=float(arrays[P + "candidates"][..., :6].astype(np.float32).std(1).mean()),
                    cand_grip_disagree_frac=float((np.abs(np.sign(arrays[P + "candidates"][:, :, :args.replan_steps, 6]
                                                          .astype(np.float32)).mean(1)) < 1).any(-1).mean()),
                    w_max_mean=float(arrays[P + "weights"].max(1).mean()))
        with open(run_dir / "episodes.jsonl", "a") as f:
            f.write(json.dumps(summ) + "\n")
        if args.job_dir:
            queue_done(Path(args.job_dir), suite, task_id, trial, row)
        print(f"[{run_name}] {suite} task{task_id} trial{trial}: success={success_at_end} once={first_success} T={T} J={j} "
              f"sample={summ['lat_sample_med']*1e3:.0f}ms q={summ['lat_q_med']*1e3:.0f}ms", flush=True)
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
