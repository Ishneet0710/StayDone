"""GPU check of the batched candidate sampler against FastWAM.infer_action, latency table, and text-cache fill.

  source /mnt/nas/ishneet/qplan/env.sh; CUDA_VISIBLE_DEVICES=<g> python scripts/check_sampler.py [--instructions_from_demos]

Checks (on a real LIBERO-10 observation after the 30 settle steps):
  1. N=1, 10 flow steps, seed 42: sampler == infer_action(seed=42) (the baseline's chunk)
  2. N=16, 3 flow steps: row i == infer_action(seed=s_i, num_inference_steps=3) for every i
  3. latency (median of 5) for N in {1,16,32,64} at 3 flow steps, and N=1 at 10 steps
  4. candidate diversity (mean per-dim std across the N=16 candidates, env space)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qplan.episodes import DATA_ROOT, list_episodes, load_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instructions_from_demos", action="store_true")
    ap.add_argument("--out", default=str(DATA_ROOT / "checks/sampler_check.json"))
    args = ap.parse_args()
    from qplan.policy import load_policy, to_env_space
    from qplan.sampler import CandidateSampler
    from qplan.features import TextCache, umt5_encode_fn
    E, cfg, model, processor, H, W, Hh = load_policy()
    print("GPU mem after load (GB):", torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9)
    from libero.libero import benchmark
    from experiments.libero.libero_utils import LIBERO_ENV_RESOLUTION, get_libero_dummy_action, get_libero_env
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    env, instr = get_libero_env(suite.get_task(0), LIBERO_ENV_RESOLUTION, cfg.seed)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(0)[0])
    for _ in range(30):
        obs, *_ = env.step(get_libero_dummy_action())
    image, proprio, _ = E._obs_to_model_input(obs, cfg=cfg, processor=processor, width=W, height=Hh,
                                              device="cuda", dtype=model.torch_dtype)
    prompt = E.DEFAULT_PROMPT.format(task=instr)
    sampler = CandidateSampler(model)
    shift = float(cfg.EVALUATION.sigma_shift)
    res = {}

    def ref(seed, steps):
        return model.infer_action(prompt=prompt, input_image=image, action_horizon=H, proprio=proprio,
                                  num_inference_steps=steps, sigma_shift=shift, seed=seed, rand_device="cpu",
                                  compile_action_infer=False)["action"]

    a_ref = ref(42, 10)
    a_b = sampler.sample(prompt, image, proprio, H, [42], 10, shift)[0]
    res["n1_seed42_maxabs_norm"] = float((a_ref - a_b).abs().max())
    seeds = list(range(1000, 1016))
    batch = sampler.sample(prompt, image, proprio, H, seeds, 3, shift)
    diffs = [float((ref(s, 3) - batch[i]).abs().max()) for i, s in enumerate(seeds)]
    res["n16_steps3_maxabs_norm_per_cand"] = diffs
    env_c = to_env_space(E, batch, processor)
    res["n16_env_std_per_dim"] = env_c.std(0).mean(0).tolist()
    # spread between candidates vs batch-numerics error
    res["n16_pairwise_maxabs_mean"] = float(np.mean([np.abs(env_c[i] - env_c[j]).max() for i in range(16)
                                                     for j in range(i + 1, 16)]))
    lat = {}
    for n, steps in ((1, 10), (1, 3), (16, 3), (32, 3), (64, 3), (16, 10)):
        ts = []
        for r in range(6):
            torch.cuda.synchronize(); t0 = time.time()
            sampler.sample(prompt, image, proprio, H, list(range(n)), steps, shift)
            torch.cuda.synchronize(); ts.append(time.time() - t0)
        lat[f"N{n}_steps{steps}"] = float(np.median(ts[1:]))
    ts = []
    for r in range(6):
        torch.cuda.synchronize(); t0 = time.time(); ref(42, 10); torch.cuda.synchronize(); ts.append(time.time() - t0)
    lat["infer_action_uncompiled_N1_steps10"] = float(np.median(ts[1:]))
    res["latency_s"] = lat
    res["gpu_max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    env.close()

    if args.instructions_from_demos:
        tc = TextCache()
        instrs = sorted({load_episode(p, images=False)[1]["instruction"] for p in list_episodes(DATA_ROOT / "demos")})
        fn = umt5_encode_fn(model)
        for s in instrs:
            e = tc.get(s, fn)
        res["text_cache_demo_instructions"] = len(instrs)
        res["text_tokens_example"] = [instrs[0], list(tc.get(instrs[0]).shape)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
