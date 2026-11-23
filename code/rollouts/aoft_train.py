"""Reward-filtered fine-tuning of FastWAM on its own recorded rollouts, ACTION-EXPERT-ONLY ("AOFT").

Why this path: FastWAM's action tokens attend only to the FIRST video frame (FastWAM._build_mot_attention_mask:
"action -> first-frame video only"), and the first-frame video tokens attend only to themselves
(first_frame_causal). So the action loss depends on the video expert only through the clean first frame, exactly
the inference path (infer_action: first-frame prefill + action denoising). We freeze the video expert (and VAE,
proprio encoder), prefill the first-frame KV cache without grad, and train the ~0.5B action expert with the repo's
own action flow-matching loss (train_action_scheduler: sample_training_t / add_noise / noise - x0 target /
training_weight, masked over padded actions). The video co-training loss is dropped (our rollouts only store
frames at replan points, every 10 steps, so the 9-frame/4-step future video target cannot be built anyway).
bf16 forward like inference; fp32 master weights + AdamW (betas 0.9/0.95 as the repo).

Samples: every replan record (t_j, 10 steps apart) of the selected episodes: input = both cameras at t_j (224x224
each, exactly the crops FastWAM saw), proprio at t_j, prompt context (cached); target = the 32 executed env actions
from t_j (padded+masked past the episode end), converted back to FastWAM's normalised action space.

  # probe memory / throughput only:
  CUDA_VISIBLE_DEVICES=0 python scripts/aoft_train.py --probe --runs oracle_argmax_train_r1 --bs 16
  # fine-tune (single GPU, or torchrun --nproc_per_node K for DDP):
  torchrun --nproc_per_node 4 scripts/aoft_train.py --runs <run dirs...> --filter success --steps 3000 --bs 16 \
      --lr 1e-5 --out data/aoft_ckpts/<name>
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qplan.episodes import DATA_ROOT, list_episodes, load_episode  # noqa: E402

H = 32


def env_to_model_action(E, processor, act_env: np.ndarray) -> torch.Tensor:
    """Inverse of qplan.policy.to_env_space: env gripper -> (1 - g)/2, then the processor's action normalizer."""
    a = torch.as_tensor(act_env, dtype=torch.float32).clone()
    a[..., -1] = (1.0 - a[..., -1]) / 2.0
    norm = processor.normalizer.normalizers["action"][processor.shape_meta["action"][0]["key"]]
    return norm.forward(a)


def load_samples(runs, filt, max_eps=0, reward_file="", rank=0, world=1, cut_file=""):
    """Returns list of episode dicts (images uint8, proprio, actions_exec, t, instruction) passing the filter."""
    eps = []
    paths = []
    for r in runs:
        root = Path(r) if Path(r).is_absolute() else DATA_ROOT / "rollouts" / r
        paths += list_episodes(root)
    learned = json.loads(Path(reward_file).read_text()) if reward_file else None
    cuts = json.loads(Path(cut_file).read_text()) if cut_file else {}   # [qplan patch] {episode key: last step + 1}
    paths = sorted(paths)[rank::world]   # DDP: each rank holds only its shard of episodes in RAM
    for p in paths:
        a, m = load_episode(p, images=False)
        if filt == "success" and not m["success"]:
            continue
        if filt == "learned":
            key = str(Path(p).relative_to(DATA_ROOT))
            if not learned.get(key, False):
                continue
        a, m = load_episode(p)
        ck = str(Path(p).relative_to(DATA_ROOT)) if Path(p).is_relative_to(DATA_ROOT) else str(p)
        if ck in cuts:   # [qplan patch] treat step `cut` as the episode end (e.g. the first success of the oracle row)
            c = int(cuts[ck]); keep = a["t"] < c
            a = dict(a, actions_exec=a["actions_exec"][:c], t=a["t"][keep], img_primary=a["img_primary"][keep],
                     img_wrist=a["img_wrist"][keep], proprio=a["proprio"][keep])
            if "candidates" in a:
                a["candidates"] = a["candidates"][keep]
        eps.append(dict(img_p=a["img_primary"], img_w=a["img_wrist"], proprio=a["proprio"],
                        cand0=a["candidates"][:, 0].astype(np.float32) if "candidates" in a else None,
                        act=a["actions_exec"], t=a["t"], instr=m["instruction"], T=m["T"],
                        replan=int(m.get("replan_steps", 10))))   # [qplan patch] for --replan_only
        if max_eps and len(eps) >= max_eps:
            break
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--filter", default="success", choices=["success", "all", "learned"])
    ap.add_argument("--reward_file", default="", help="json {episode key: keep bool} for --filter learned")
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=16, help="per-GPU batch")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--out", default="")
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--probe", action="store_true", help="measure memory/throughput for a few steps and exit")
    ap.add_argument("--probe_full", action="store_true", help="probe a FULL-DiT joint (video+action) step, synthetic data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_only", type=int, default=0, help="no training: mean loss over K batches (sanity check)")
    ap.add_argument("--target", default="executed", choices=["executed", "cand0"],
                    help="cand0 (sanity check only): target = the policy's own first sampled chunk at that record")
    ap.add_argument("--init", default="", help="action-expert checkpoint to start from / evaluate")
    # [qplan patch] 22 Nov (AOFT_ROOTCAUSE.md): supervise only the decision the policy actually made. Defaults keep
    # the old behaviour (every recorded observation, all 32 positions of the executed window).
    ap.add_argument("--replan_only", action="store_true",
                    help="keep only records taken at a replan step (t %% replan_steps == 0), i.e. the observations "
                         "the policy was really queried on")
    ap.add_argument("--cut_file", default="",
                    help="json {episode key: step}: drop everything from that step on (episode treated as ending "
                         "there; e.g. first_success_step for the oracle row = no post-success tail)")
    ap.add_argument("--prefix_len", type=int, default=0,
                    help="if > 0, loss only on the first K chunk positions (K = replan_steps = the executed prefix); "
                         "positions K..31 are never executed and are masked")
    # [qplan 22 Nov] control row "oracle + demos": mix the LIBERO-10 training demos (converted, data/demos/libero10,
    # 388 episodes incl. the 39 'val' ones) into every batch
    ap.add_argument("--demo_dir", default="", help="episode dir of converted demos (e.g. .../data/demos/libero10)")
    ap.add_argument("--demo_frac", type=float, default=0.5, help="fraction of each batch drawn from the demos")
    args = ap.parse_args()

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    if ddp:
        torch.distributed.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(args.seed + rank)
    rng = np.random.default_rng(args.seed + rank)

    from qplan.policy import load_policy
    from qplan.sampler import prompt_ctx_file
    E, cfg, model, processor, Hh, W, Hi = load_policy(text_encoder=False)
    dev = model.device
    model.requires_grad_(False)

    if args.probe_full:
        probe_full(model, args)
        return

    if args.init:
        sd = torch.load(args.init, map_location="cpu")["action_expert"]
        model.action_expert.load_state_dict(sd)
    params = list(model.action_expert.parameters())
    for p in params:
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in params)
    master = [p.detach().float().clone().requires_grad_(False) for p in params]
    opt = torch.optim.AdamW(master, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    if rank == 0:
        print(f"trainable (action expert) params: {n_train/1e6:.1f}M; frozen total "
              f"{sum(p.numel() for p in model.parameters())/1e9:.2f}B", flush=True)

    t0 = time.time()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    eps = load_samples(args.runs, args.filter, args.max_eps or (40 if args.probe else 0), args.reward_file, rank, world,
                       args.cut_file)
    index = [(e_i, j) for e_i, e in enumerate(eps) for j in range(len(e["t"]))
             if not args.replan_only or int(e["t"][j]) % e["replan"] == 0]   # [qplan patch]
    demo_index = []
    if args.demo_dir:   # demos: all episodes (always successful), records every 10 steps = replan points
        n0 = len(eps)
        eps += load_samples([args.demo_dir], "all", 0, "", rank, world, "")
        demo_index = [(e_i, j) for e_i in range(n0, len(eps)) for j in range(len(eps[e_i]["t"]))
                      if not args.replan_only or int(eps[e_i]["t"][j]) % eps[e_i]["replan"] == 0]
    if rank == 0:
        print(f"loaded {len(eps)} episodes, {len(index)} rollout samples + {len(demo_index)} demo samples "
              f"in {time.time()-t0:.0f}s", flush=True)
    ctx_cache = {}

    def context_for(instr):
        if instr not in ctx_cache:
            d = torch.load(prompt_ctx_file(E.DEFAULT_PROMPT.format(task=instr)))
            ctx_cache[instr] = (d["ctx"].to(dev), d["mask"].to(dev))
        return ctx_cache[instr]

    def make_batch(B):
        nd = int(round(B * args.demo_frac)) if demo_index else 0
        sel = [index[i] for i in rng.integers(0, len(index), size=B - nd)]
        sel += [demo_index[i] for i in rng.integers(0, len(demo_index), size=nd)]
        imgs, prop, acts, pads, ctxs, masks = [], [], [], [], [], []
        for e_i, j in sel:
            e = eps[e_i]
            rgb = np.concatenate([e["img_p"][j], e["img_w"][j]], axis=1)              # [224,448,3]
            imgs.append(torch.from_numpy(rgb))
            prop.append(E._normalize_proprio(e["proprio"][j], processor)[0])
            tj = int(e["t"][j])
            a = e["act"][tj: tj + H] if args.target == "executed" else e["cand0"][j]
            pad = np.zeros(H, dtype=bool)
            if len(a) < H:
                fill = np.zeros((H - len(a), 7), np.float32); fill[:, -1] = a[-1, -1]
                pad[len(a):] = True
                a = np.concatenate([a, fill])
            if args.prefix_len:   # [qplan patch] only the executed prefix is supervised
                pad[args.prefix_len:] = True
            acts.append(env_to_model_action(E, processor, a)); pads.append(torch.from_numpy(pad))
            c, m = context_for(e["instr"]); ctxs.append(c); masks.append(m)
        x = torch.stack(imgs).permute(0, 3, 1, 2).to(dev, dtype=model.torch_dtype) * (2.0 / 255.0) - 1.0
        return (x, torch.stack(prop).to(dev, model.torch_dtype), torch.stack(acts).to(dev, model.torch_dtype),
                torch.stack(pads).to(dev), torch.cat(ctxs), torch.cat(masks))

    def loss_fn(batch):
        x, prop, act, pad, ctx, cmask = batch
        B = x.shape[0]
        with torch.no_grad():
            first = model.vae.model.encode(x.unsqueeze(2), model.vae.scale)               # [B,z,1,h,w]
            context, context_mask = model._append_proprio_to_context(ctx, cmask, prop)
            fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
            tv = torch.zeros((B,), dtype=first.dtype, device=dev)
            (vt, _t, vmod, vctx, vcm, vfreq, _f, _h, _w, tpf) = model.video_expert.prepare(
                x=first, timestep=tv, context=context, context_mask=context_mask, action=None,
                fuse_vae_embedding_in_latents=fuse)
            vlen = int(vt.shape[1])
            attn = model._build_mot_attention_mask(video_seq_len=vlen, action_seq_len=H,
                                                   video_tokens_per_frame=tpf, device=dev)
            ck, cv = model.mot.prefill_video_cache_tensor(video_tokens=vt, video_freqs=vfreq, video_t_mod=vmod,
                                                          video_context=vctx, video_context_mask=vcm,
                                                          video_attention_mask=attn[:vlen, :vlen])
        sch = model.train_action_scheduler
        noise = torch.randn_like(act)
        ts = sch.sample_training_t(batch_size=B, device=dev, dtype=act.dtype)
        noisy = sch.add_noise(act, noise, ts)
        target = sch.training_target(act, noise, ts)
        pred = model._denoise_action_with_video_cache(latents_action=noisy, timestep_action=ts, context=context,
                                                      context_mask=context_mask, video_cache_k=ck, video_cache_v=cv,
                                                      action_attention_mask=attn[vlen:, :])
        tok = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=2)
        valid = (~pad).float()
        per = (tok * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        w = sch.training_weight(ts).float()
        return (per * w).mean()

    if args.eval_only:
        torch.manual_seed(123); rng.bit_generator.state = np.random.default_rng(123).bit_generator.state
        with torch.no_grad():
            ls = [loss_fn(make_batch(args.bs)).item() for _ in range(args.eval_only)]
        print(json.dumps({"eval_only": args.runs, "filter": args.filter, "n_batches": args.eval_only, "bs": args.bs,
                          "loss_mean": float(np.mean(ls)), "loss_sem": float(np.std(ls) / np.sqrt(len(ls)))}), flush=True)
        return
    out = Path(args.out) if args.out else None
    if out and rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    log = open(out / "train_log.jsonl", "a") if (out and rank == 0) else None
    n_steps = 6 if args.probe else args.steps
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for s in range(1, n_steps + 1):
        torch.cuda.synchronize(); ts0 = time.time()
        loss = loss_fn(make_batch(args.bs))
        loss.backward()
        grads = [p.grad for p in params]
        if ddp:
            for g in grads:
                torch.distributed.all_reduce(g, op=torch.distributed.ReduceOp.AVG)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        for m, p in zip(master, params):
            m.grad = p.grad.float()
            p.grad = None
        opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for m, p in zip(master, params):
                p.copy_(m.to(p.dtype))
        torch.cuda.synchronize(); times.append(time.time() - ts0); losses.append(loss.item())
        if not np.isfinite(losses[-1]):
            raise SystemExit(f"non-finite loss at step {s}")
        if rank == 0 and (args.probe or s % 50 == 0):
            rec = dict(step=s, loss=float(np.mean(losses[-50:])), grad_norm=float(gn), s_per_step=float(np.median(times[-50:])),
                       peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            print(rec, flush=True)
            if log:
                log.write(json.dumps(rec) + "\n"); log.flush()
        if out and rank == 0 and not args.probe and (s % args.save_every == 0 or s == n_steps):
            torch.save({"action_expert": model.action_expert.state_dict(), "step": s, "args": vars(args)},
                       out / f"action_expert_step{s}.pt")
    if args.probe and rank == 0:
        st = float(np.median(times[2:]))
        print(json.dumps({"probe": "action_only", "bs": args.bs, "s_per_step": st, "steps_per_hour": 3600 / st,
                          "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "trainable_M": n_train / 1e6,
                          "loss_first_steps": losses}), flush=True)


def probe_full(model, args):
    """Memory/time of one FULL DiT (video+action experts) joint training step with the repo's training_loss, plain
    AdamW without ZeRO (optimizer states measured separately/analytically), synthetic batch."""
    dev = model.device
    model.dit.requires_grad_(True)
    if model.proprio_encoder is not None:
        model.proprio_encoder.requires_grad_(True)
    n = sum(p.numel() for p in model.dit.parameters())
    B = args.bs
    sample = {"video": torch.rand(B, 3, 9, 224, 448, device=dev) * 2 - 1,
              "action": torch.randn(B, 32, 7, device=dev).clamp(-1, 1),
              "proprio": torch.randn(B, 33, 8, device=dev).clamp(-1, 1),
              "context": torch.randn(B, 128, 4096, device=dev) * 0.1,
              "context_mask": torch.ones(B, 128, dtype=torch.bool, device=dev)}
    torch.cuda.reset_peak_memory_stats()
    res = {"probe": "full_dit_fwd_bwd", "bs": B, "dit_params_B": n / 1e9}
    try:
        times = []
        for _ in range(3):
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model.training_loss(sample)
            loss.backward()
            for p in model.dit.parameters():
                p.grad = None
            torch.cuda.synchronize(); times.append(time.time() - t0)
        res.update(ok=True, s_per_fwd_bwd=float(np.median(times[1:])),
                   peak_mem_gb_weights_grads_acts=torch.cuda.max_memory_allocated() / 1e9)
    except torch.OutOfMemoryError as e:
        res.update(ok=False, error="OOM", peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
    res["adam_fp32_master_m_v_gb_unsharded"] = n * 12 / 1e9
    res["adam_gb_per_gpu_zero1_8gpus"] = n * 12 / 8 / 1e9
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
