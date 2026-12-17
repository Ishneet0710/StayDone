"""Timer controls for the two development tasks. No development outcomes enter fitting."""

import argparse
import json
from pathlib import Path

import numpy as np

from roboeval_pending_development import FAMILIES, starts
from roboeval_timing import read_jsonl, replay_branch, write_json, write_jsonl

# Both target tasks have the same 400-step budget. The submitted pi05 timers were both 90.
GRID = tuple(range(10, 401, 10))


def fit(counts):
    # Prefer the earliest time in a tie.
    return max(GRID, key=lambda t: counts[GRID.index(t)])


def calibrate(source):
    tags = json.loads((source / "confirmed-trigger/locked_config.json").read_text())["calibration_tags"]
    split = read_jsonl(source / "split_ids.jsonl")
    counts = {}
    used = []
    for family in FAMILIES:
        records = [r for r in split if r["split"] == "calibration" and r["family"] == family]
        expected = [f"{family}_{s}_r0" for s in range(9000000, 9000006)]
        if sorted(r["tag"] for r in records) != expected or not set(expected).issubset(tags):
            raise ValueError("Source split mismatch")
        traces = []
        for r in records:
            with np.load(Path(r["directory"]) / "trace" / (r["tag"] + ".npz"), allow_pickle=False) as trace:
                success = trace["succ"].astype(bool)
            values = np.zeros(400, dtype=bool)
            values[:len(success)] = success[:400]
            traces.append(values)
            used.append(r["tag"])
        counts[family] = np.sum(traces, axis=0)[np.array(GRID) - 1].tolist()
    pooled = np.sum(list(counts.values()), axis=0).tolist()
    return dict(source_tags=used, grid=GRID, predicate_counts=counts,
                shared=fit(pooled), per_task={f: fit(c) for f, c in counts.items()}, historical=90)


def evaluate(root, output):
    import replay_lib

    frozen = calibrate(root / "runs/stop-or-continue-ten-step-20261214")
    write_json(output / "timer_config.json", frozen)
    print(frozen, flush=True)
    get_env = replay_lib.make_envs_factory()
    for family, job in zip(FAMILIES, (96230, 96231), strict=True):
        run = root / f"runs/roboeval-pending-plan-development-{job}.pbs201"
        env = get_env(family)
        times = {**{k: frozen[k] for k in ("historical", "shared")}, "per_task": frozen["per_task"][family]}
        rows = []
        for start in starts(run, family):
            with np.load(run / "trace" / f"{start.tag}.npz", allow_pickle=False) as trace:
                actions, reference = trace["actions"], trace["succ"]
            held = {t: replay_branch(env, start, actions, reference, t, t) for t in sorted(set(times.values()))}
            if not all(b["prefix_exact"] for b in held.values()):
                raise ValueError(f"Timer replay mismatch for {start.tag}")
            rows.append(dict(tag=start.tag, **{k: held[t] for k, t in times.items()}))
        write_jsonl(output / f"{family}.jsonl", rows)
        print(family, {k: sum(r[k]["end"] for r in rows) for k in times}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    evaluate(Path.cwd(), parser.parse_args().output)
