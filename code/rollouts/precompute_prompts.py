"""Precompute, once, the FastWAM prompt context (umt5-xxl on the templated prompt) and the Q's instruction tokens for
every task in the given task files, so rollout workers can run with --no_text_encoder (~11 GB less GPU memory).

  source env_plus.sh; export QPLAN_CLEAN_PROMPT=1
  CUDA_VISIBLE_DEVICES=<g> python scripts/precompute_prompts.py /mnt/nas/ishneet/qplan/libero_plus_tasks.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from qplan.features import TextCache, umt5_encode_fn
    from qplan.policy import instruction_for, load_policy
    from qplan.sampler import CandidateSampler, prompt_ctx_file
    E, cfg, model, *_ = load_policy()
    from libero.libero import benchmark
    sampler = CandidateSampler(model)
    tc = TextCache()
    fn = umt5_encode_fn(model)
    suites = {}
    instrs = set()
    for tf in sys.argv[1:]:
        for line in Path(tf).read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            s, i = line.split(",")[:2]
            if s not in suites:
                suites[s] = benchmark.get_benchmark_dict()[s]()
            instrs.add(instruction_for(suites[s].get_task(int(i))))
    n_new = 0
    for ins in sorted(instrs):
        prompt = E.DEFAULT_PROMPT.format(task=ins)
        if not prompt_ctx_file(prompt).exists():
            n_new += 1
        sampler._context(prompt)
        tc.get(ins, fn)
    print(f"{len(instrs)} unique instructions cached ({n_new} new FastWAM contexts)")


if __name__ == "__main__":
    main()
