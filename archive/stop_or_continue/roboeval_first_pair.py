"""Compare an immediate hold with one more second of recorded policy execution at first success.

This is a privileged diagnostic on existing train rollouts. It does not implement an online trigger.
"""

import argparse
from pathlib import Path

import numpy as np

from roboeval_guard import SOURCES
from roboeval_timing import (FORCED_TERMINATIONS, STEPS_PER_SECOND, Start, read_jsonl,
                             replay_branch, write_jsonl)


def evaluate(family, partition, output):
    import replay_lib

    source, limit, _ = SOURCES[family]
    path = Path.cwd() / f"runs/roboeval-collection-{source}.pbs201/train"
    env = replay_lib.make_envs_factory()(family)
    episodes = sorted(read_jsonl(path / "episodes.jsonl"), key=lambda e: e["seed"])
    window = STEPS_PER_SECOND
    rows = []
    for seed, ep in zip(range(8000000, 8000016), episodes, strict=True):
        if (seed % 2) != partition:
            continue
        tag = f"{family}_{seed}_r0"
        c = ep["cont"]
        if (ep["family"], ep["seed"], ep["repeat"], c["norm_steps"], c["tag"]) != (family, seed, 0, limit, tag):
            raise ValueError(tag)
        pred = c["succ"][:limit]
        at = pred.find("1") + 1
        row = dict(tag=tag, at=at or None, initial=c["init_hash"], termination=ep["termination"],
                   reason=None, now=None, later=None, executed=None)
        if not at:
            row["reason"] = "unreached"
        elif at + window > limit:
            row["reason"] = "outside_budget"
        else:
            start = Start(family, "train", seed, tag, str(path), limit, "", ep["termination"], c["init_hash"])
            with np.load(path / "trace" / (tag + ".npz")) as trace:
                actions, reference = trace["actions"], trace["succ"]
            if (len(actions) != len(reference) or len(pred) != min(len(actions), limit)
                    or not np.array_equal(reference[:limit], [v == "1" for v in pred])):
                raise ValueError(tag)
            rng = np.random.get_state()
            now = replay_branch(env, start, actions.copy(), reference, at, at, extra_hold=window)
            np.random.set_state(rng)
            later = replay_branch(env, start, actions.copy(), reference, at + window, at)
            if (not (now["prefix_exact"] and later["prefix_exact"] and now["checkpoint_fingerprint"])
                    or now["checkpoint_fingerprint"] != later["checkpoint_fingerprint"] or now["forced_failure"]
                    or (later["forced_failure"] and ep["termination"] not in FORCED_TERMINATIONS)):
                raise ValueError(f"Invalid branch {tag}: {now} vs {later}")
            # A forced failure is absorbing. No goal can be credited after that failure.
            executed = pred[at:at+window]
            if later["forced_failure"]:
                executed = executed[:later["steps"]-at-1].ljust(window, "0")
            if len(executed) != window:
                raise ValueError("Incomplete continuation " + tag)
            row.update(now=now, later=later, executed=executed)
        rows.append(row)
    write_jsonl(output / f"{family}-{partition}.jsonl", rows)
    print("Completed", family, partition, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=SOURCES)
    parser.add_argument("partition", type=int, choices=[0, 1])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.family, args.partition, args.output)
