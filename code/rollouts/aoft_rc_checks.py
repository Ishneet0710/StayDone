"""AOFT root-cause checks (22 Nov): is the reward-filtered fine-tuning input construction identical to inference?

  source /mnt/nas/ishneet/qplan/env_plus.sh; export QPLAN_CLEAN_PROMPT=1
  CUDA_VISIBLE_DEVICES=g python qplan_code/scripts/aoft_rc_checks.py --out data/checks/aoft_rootcause/checks

What it does (frozen FastWAM + each fine-tuned action expert, all through aoft_train.py's batch construction):
  A  recorded training inputs -> 10-step sample with the recorded seed  vs  the chunk the policy produced at rollout
     time (rp_candidates). Near-zero difference <=> image / proprio / prompt / action conversions are right.
     Done through (i) the batched training forward path and (ii) the inference sampler (CandidateSampler).
  B  action conversion round trip env <-> model space.
  C  flow-matching loss (the training loss, on a fixed grid of noise levels, common random numbers) per chunk
     position, per replan phase and pre/post first success; on the fine-tuning data, on failed episodes, on the
     LIBERO-10 demos and on the frozen policy's held-out eval rollouts.
  D  behaviour drift: each fine-tuned model's 10-step sample (same seed) vs the frozen policy's, on identical inputs.
  E  weight drift per tensor; 0-step checkpoint identity.
Writes <out>.json (summary) and <out>.npz (raw per-sample arrays).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CODE = Path("/mnt/nas/ishneet/qplan/qplan_code")
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
from qplan.episodes import DATA_ROOT, list_episodes, load_episode  # noqa: E402
from aoft_train import H, env_to_model_action  # noqa: E402

CK = DATA_ROOT / "aoft_ckpts"
RC = DATA_ROOT / "checks/aoft_rootcause"
U_GRID = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--n_train_eps", type=int, default=64)
    ap.add_argument("--rows", default="oracle,unfiltered,robometer_4b")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ckpts", default="", help="extra checkpoints: name=path,name=path")
    ap.add_argument("--datasets", default="train_success,train_fail,demos,heldout_frozen")
    ap.add_argument("--seed_spread", action="store_true",
                    help="also sample the FROZEN model with seed+1 on the same inputs (row 'frozen_seedp1'): the "
                         "policy's own action spread, to compare with the cloning error of a fine-tuned model")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    from qplan.policy import load_policy, to_env_space
    from qplan.sampler import CandidateSampler, prompt_ctx_file
    E, cfg, model, processor, Hh, W, Hi = load_policy(text_encoder=False)
    dev = model.device
    model.requires_grad_(False)
    sd0 = {k: v.detach().cpu().clone() for k, v in model.action_expert.state_dict().items()}
    sigma_shift = float(cfg.EVALUATION.sigma_shift)
    res = {"sigma_shift_eval": sigma_shift, "train_action_shift": float(model.train_action_scheduler.shift),
           "infer_action_shift": float(model.infer_action_scheduler.shift), "torch_dtype": str(model.torch_dtype)}
    raw = {}

    ctx_cache = {}

    def context_for(instr):
        if instr not in ctx_cache:
            d = torch.load(prompt_ctx_file(E.DEFAULT_PROMPT.format(task=instr)))
            ctx_cache[instr] = (d["ctx"].to(dev), d["mask"].to(dev))
        return ctx_cache[instr]

    def batch_inputs(items):
        """items: list of (episode arrays, record index j, instruction). EXACTLY aoft_train.make_batch's inputs."""
        imgs, prop, ctxs, masks = [], [], [], []
        for a, j, instr in items:
            rgb = np.concatenate([a["img_primary"][j], a["img_wrist"][j]], axis=1)
            imgs.append(torch.from_numpy(rgb))
            prop.append(E._normalize_proprio(a["proprio"][j], processor)[0])
            c, m = context_for(instr); ctxs.append(c); masks.append(m)
        x = torch.stack(imgs).permute(0, 3, 1, 2).to(dev, dtype=model.torch_dtype) * (2.0 / 255.0) - 1.0
        return x, torch.stack(prop).to(dev, model.torch_dtype), torch.cat(ctxs), torch.cat(masks)

    @torch.no_grad()
    def cond(x, prop, ctx, cmask):
        """EXACTLY the no_grad block of aoft_train.loss_fn."""
        B = x.shape[0]
        first = model.vae.model.encode(x.unsqueeze(2), model.vae.scale)
        context, context_mask = model._append_proprio_to_context(ctx, cmask, prop)
        fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
        tv = torch.zeros((B,), dtype=first.dtype, device=dev)
        (vt, _t, vmod, vctx, vcm, vfreq, _f, _h, _w, tpf) = model.video_expert.prepare(
            x=first, timestep=tv, context=context, context_mask=context_mask, action=None,
            fuse_vae_embedding_in_latents=fuse)
        vlen = int(vt.shape[1])
        attn = model._build_mot_attention_mask(video_seq_len=vlen, action_seq_len=H, video_tokens_per_frame=tpf, device=dev)
        ck, cv = model.mot.prefill_video_cache_tensor(video_tokens=vt, video_freqs=vfreq, video_t_mod=vmod,
                                                      video_context=vctx, video_context_mask=vcm,
                                                      video_attention_mask=attn[:vlen, :vlen])
        return context, context_mask, ck, cv, attn[vlen:, :]

    def denoise(c, lat, ts):
        context, context_mask, ck, cv, act_attn = c
        return model._denoise_action_with_video_cache(latents_action=lat, timestep_action=ts, context=context,
                                                      context_mask=context_mask, video_cache_k=ck, video_cache_v=cv,
                                                      action_attention_mask=act_attn)

    @torch.no_grad()
    def sample_trainpath(c, seeds, steps=10):
        """10-step Euler sampling (the inference schedule) on top of the TRAINING forward path, batched."""
        B = len(seeds)
        noise = [torch.randn((1, H, 7), generator=torch.Generator(device="cpu").manual_seed(int(s)), device="cpu",
                             dtype=torch.float32) for s in seeds]
        lat = torch.cat(noise, 0).to(device=dev, dtype=model.torch_dtype)
        ts, deltas = model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=steps, device=dev, dtype=lat.dtype, shift_override=sigma_shift)
        for t_a, d_a in zip(ts, deltas):
            pred = denoise(c, lat, t_a.unsqueeze(0).to(dtype=lat.dtype, device=dev).expand(B))
            lat = model.infer_action_scheduler.step(pred, d_a, lat)
        return lat.detach().to("cpu", torch.float32)

    @torch.no_grad()
    def fm_tokens(c, act, seed):
        """Per-token flow-matching loss [U,B,H] (mean over the 7 action dims) at the U_GRID noise levels, and the
        scheduler's training weights [U]. Same noise for every model (common random numbers)."""
        sch = model.train_action_scheduler
        B = act.shape[0]
        g = torch.Generator(device="cpu").manual_seed(seed)
        out, ws = [], []
        for u in U_GRID:
            noise = torch.randn(act.shape, generator=g, dtype=torch.float32).to(dev, act.dtype)
            sigma = sch._phi(torch.full((B,), u, dtype=torch.float32), sch.shift)
            ts = (sigma * float(sch.num_train_timesteps)).to(dev, act.dtype)
            noisy = sch.add_noise(act, noise, ts)
            target = sch.training_target(act, noise, ts)
            pred = denoise(c, noisy, ts)
            out.append(F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=2).cpu())
            ws.append(float(sch.training_weight(ts[:1]).float()))
        return torch.stack(out).numpy(), np.asarray(ws)

    def target_exec(a, t):
        """aoft_train.make_batch's executed-action target + pad mask."""
        x = a["actions_exec"][t: t + H]
        pad = np.zeros(H, dtype=bool)
        if len(x) < H:
            fill = np.zeros((H - len(x), 7), np.float32); fill[:, -1] = x[-1, -1]
            pad[len(x):] = True
            x = np.concatenate([x, fill])
        return env_to_model_action(E, processor, x), pad

    # ---------------------------------------------------------------- datasets
    labels = json.loads((DATA_ROOT / "rollouts/fresh_fixedH/oracle_labels.json").read_text())
    oracle = json.loads((DATA_ROOT / "rollouts/fresh_fixedH/filters/oracle.json").read_text())
    keys = sorted(labels)
    succ = [k for k in keys if k in oracle]
    fail = [k for k in keys if not labels[k]["success_at_end"]]
    n_eps = 8 if args.quick else args.n_train_eps

    def pick(lst, n):
        return [lst[i] for i in sorted(rng.choice(len(lst), size=min(n, len(lst)), replace=False))]

    def fresh_items(klist, per_ep):
        """per episode: per_ep records, half at replan phase (t % 20 == 0: obs record AND replan), half anywhere."""
        items = []
        for k in klist:
            a, m = load_episode(DATA_ROOT / k)
            t = a["t"]
            rp = np.where(t % 20 == 0)[0]
            js = list(rng.choice(rp, size=per_ep // 2, replace=False)) + list(rng.choice(len(t), size=per_ep - per_ep // 2, replace=False))
            for j in js:
                tj = int(t[j])
                kk = tj // 10 if tj % 10 == 0 else -1
                tgt, pad = target_exec(a, tj)
                own = None
                if kk >= 0:
                    assert int(a["rp_t"][kk]) == tj
                    own = a["rp_candidates"][kk, 0].astype(np.float32)          # env space, gripper not binarised
                items.append(dict(a=a, j=int(j), instr=m["instruction"], t=tj, phase=tj % 10, tgt=tgt, pad=pad, own=own,
                                  seed=int(a["rp_seeds"][kk, 0]) if kk >= 0 else 42,
                                  fs=int(m["first_success_step"]), key=k))
        return items

    def replan_items(paths, per_ep):
        """replan-level episode files (demos, eval rollouts): records every 10 steps."""
        items = []
        for p in paths:
            a, m = load_episode(p)
            for j in rng.choice(len(a["t"]), size=min(per_ep, len(a["t"])), replace=False):
                tj = int(a["t"][j])
                tgt, pad = target_exec(a, tj)
                own = a["candidates"][j, 0].astype(np.float32) if "candidates" in a else None
                items.append(dict(a=a, j=int(j), instr=m["instruction"], t=tj, phase=0, tgt=tgt, pad=pad, own=own,
                                  seed=int(a["seeds"][j, 0]) if "seeds" in a else 42,
                                  fs=int(m.get("first_success_step", -1)), key=str(p)))
        return items

    t0 = time.time()
    demos = list_episodes(DATA_ROOT / "demos/libero10")
    held = list_episodes(DATA_ROOT / "rollouts/aoft_eval_frozen")
    # always build all four sets (same rng stream => identical samples in every invocation), then drop unused ones
    data = {
        "train_success": fresh_items(pick(succ, n_eps), 8),
        "train_fail": fresh_items(pick(fail, n_eps // 2), 8),
        "demos": replan_items(pick(demos, n_eps // 2), 8),
        "heldout_frozen": replan_items(pick(held, n_eps), 6),
    }
    want = set(args.datasets.split(","))
    data = {k: v for k, v in data.items() if k in want}
    print({k: len(v) for k, v in data.items()}, f"loaded in {time.time()-t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- B: conversion round trip
    xs = torch.randn(64, H, 7).clamp(-1.2, 1.2)
    rt = env_to_model_action(E, processor, to_env_space(E, xs.clone(), processor))
    res["B_roundtrip_max_abs_err"] = float((rt - xs).abs().max())
    norm = processor.normalizer.normalizers["action"][processor.shape_meta["action"][0]["key"]]
    res["B_action_scale"] = [float(v) for v in norm.scale]; res["B_action_offset"] = [float(v) for v in norm.offset]

    # ---------------------------------------------------------------- A(ii): inference sampler on recorded inputs
    sampler = CandidateSampler(model)
    its = [it for ds in ("train_success", "train_fail") if ds in data for it in data[ds] if it["own"] is not None][:24]
    d_inf = []
    for it in its:
        x, prop, _c, _m = batch_inputs([(it["a"], it["j"], it["instr"])])
        cn = sampler.sample(E.DEFAULT_PROMPT.format(task=it["instr"]), x[0], prop, H, [it["seed"]], 10, sigma_shift)
        env = to_env_space(E, cn, processor)[0]
        d_inf.append(np.abs(env - it["own"]).max())
    res["A_inference_sampler_vs_recorded_max_abs"] = dict(n=len(its), mean=float(np.mean(d_inf)) if its else None,
                                                          max=float(np.max(d_inf)) if its else None)
    print("A(ii)", res["A_inference_sampler_vs_recorded_max_abs"], flush=True)

    # ---------------------------------------------------------------- models
    states = {"frozen": None}
    for r in args.rows.split(","):
        p = CK / r / "action_expert_step3000.pt"
        if r and p.exists():
            states[r] = p
    for item in [x for x in args.ckpts.split(",") if x]:
        nm, pth = item.split("=")
        states[nm] = Path(pth)
    z = RC / "zero_step/action_expert_step1.pt"
    drift = {}
    for name, p in states.items():
        if p is None:
            continue
        sd = torch.load(p, map_location="cpu")["action_expert"]
        num = den = 0.0; per = []
        for k, v0 in sd0.items():
            d = (sd[k].float() - v0.float())
            n2, d2 = float(d.pow(2).sum()), float(v0.float().pow(2).sum())
            num += n2; den += d2
            per.append((k, (n2 / max(d2, 1e-30)) ** 0.5, float(d.abs().max()), int(v0.numel())))
        per.sort(key=lambda r: -r[1])
        drift[name] = dict(rel_l2=(num / den) ** 0.5, top=[(k, round(r, 4), round(m, 5), n) for k, r, m, n in per[:8]],
                           median_rel=float(np.median([r for _, r, _, _ in per])))
        del sd
    if z.exists():
        sdz = torch.load(z, map_location="cpu")["action_expert"]
        res["E_zero_step_identical"] = bool(all(torch.equal(sdz[k], sd0[k]) for k in sd0) and set(sdz) == set(sd0))
        res["E_zero_step_dtype"] = str(next(iter(sdz.values())).dtype)
        del sdz
    res["E_weight_drift"] = drift
    print("E", json.dumps({k: (v["rel_l2"], v["median_rel"]) for k, v in drift.items()}), res.get("E_zero_step_identical"), flush=True)

    # ---------------------------------------------------------------- A(i), C, D per model
    if args.seed_spread:
        states = {"frozen": None, "frozen_seedp1": None, **{k: v for k, v in states.items() if k != "frozen"}}
    for name, p in states.items():
        model.action_expert.load_state_dict(sd0 if p is None else torch.load(p, map_location="cpu")["action_expert"])
        soff = 1 if name == "frozen_seedp1" else 0
        for ds, items in data.items():
            L, S, Lo = [], [], []
            for b0 in range(0, len(items), args.bs):
                chunk = items[b0: b0 + args.bs]
                c = cond(*batch_inputs([(it["a"], it["j"], it["instr"]) for it in chunk]))
                act = torch.stack([it["tgt"] for it in chunk]).to(dev, model.torch_dtype)
                tok, ws = fm_tokens(c, act, seed=1000 + b0)
                L.append(tok)
                S.append(sample_trainpath(c, [it["seed"] + soff for it in chunk]))
                if all(it["own"] is not None for it in chunk):      # replan-level sets: loss on the policy's own chunk
                    own = torch.stack([env_to_model_action(E, processor, it["own"]) for it in chunk]).to(dev, model.torch_dtype)
                    Lo.append(fm_tokens(c, own, seed=1000 + b0)[0])
            raw[f"{name}/{ds}/tok"] = np.concatenate(L, 1)                                   # [U,N,H]
            raw[f"{name}/{ds}/sample_env"] = to_env_space(E, torch.cat(S), processor)       # [N,H,7]
            if Lo:
                raw[f"{name}/{ds}/tok_own"] = np.concatenate(Lo, 1)
            raw["w"] = ws
            print(name, ds, "done", f"{time.time()-t0:.0f}s", flush=True)
    for ds, items in data.items():
        raw[f"meta/{ds}/t"] = np.array([it["t"] for it in items]); raw[f"meta/{ds}/phase"] = np.array([it["phase"] for it in items])
        raw[f"meta/{ds}/fs"] = np.array([it["fs"] for it in items]); raw[f"meta/{ds}/pad"] = np.stack([it["pad"] for it in items])
        raw[f"meta/{ds}/has_own"] = np.array([it["own"] is not None for it in items])
        raw[f"meta/{ds}/own_env"] = np.stack([it["own"] if it["own"] is not None else np.full((H, 7), np.nan, np.float32) for it in items])
        raw[f"meta/{ds}/tgt_env"] = np.stack([np.asarray(to_env_space(E, it["tgt"][None].clone(), processor)[0]) for it in items])
        raw[f"meta/{ds}/key"] = np.array([it["key"] for it in items])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out) + ".npz", **raw)
    Path(str(out) + ".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
