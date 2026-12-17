"""Separate calibration diagnostic for releases of grippers commanded closed at reset."""

import argparse
import json
from pathlib import Path

import numpy as np

from roboeval_release import ROOT, events, protocol
from roboeval_timing import Start, read_jsonl, replay_branch, write_jsonl

# The source calibration split is external to both the 830 and 840 development collections.
SOURCES = {"CubeHandover": (90008, 400, 90), "StackTwoBlocks": (90039, 400, 90),
           **protocol()["archive"]}


def choices(commands, limit, cfg):
    signals = dict(original=None, transition=None, combined=None)
    for e in events(commands[:limit], cfg):
        # At opening t the close streak began at t-prior. If that was the first
        # command, no open-to-close transition was ever observed for this streak.
        armed = e["step"] - e["prior"] > 1
        active = dict(original=e["accept"], transition=armed, combined=armed and e["accept"])
        for name, valid in active.items():
            if valid and signals[name] is None:
                signals[name] = e["step"]
    return signals, {k: min((t or limit) + cfg["settle"], limit) for k, t in signals.items()}


def evaluate(family, output):
    import replay_lib
    source, limit, timer = SOURCES[family]
    folder = Path.cwd() / f"runs/roboeval-collection-{source}.pbs201/calibration"
    eps = [ep for ep in read_jsonl(folder / "episodes.jsonl") if ep["repeat"] == 0]
    env = replay_lib.make_envs_factory()(family)
    rows = []
    for seed, ep in zip(range(9000000, 9000006), sorted(eps, key=lambda x: x["seed"]), strict=True):
        tag = f"{family}_{seed}_r0"
        c = ep["cont"]
        if (ep["family"], ep["seed"], c["norm_steps"], c["tag"]) != (family, seed, limit, tag):
            raise ValueError(f"Bad calibration row for {tag}")
        start = Start(family, "calibration", seed, tag, str(folder), limit, "", ep["termination"], c["init_hash"])
        with np.load(folder / "trace" / (tag + ".npz")) as trace:
            actions, reference = trace["actions"], trace["succ"]
        if not np.isin(actions[:, 12:14], (0, 1)).all():
            raise ValueError(tag)
        commands = actions[:limit, 12:14].astype(int).tolist()
        signals, stops = choices(commands, limit, protocol())
        stops.update(historical=timer, deadline=limit)
        holds = {str(t): replay_branch(env, start, actions, reference, t, t) for t in sorted(set(stops.values()))}
        if not all(b["prefix_exact"] for b in holds.values()):
            raise ValueError(f"Replay mismatch for {tag}")
        rows.append(dict(tag=tag, initial=c["init_hash"], commands=commands, signals=signals,
                         stops=stops, holds=holds, predicates=c["succ"][:limit]))
    write_jsonl(output / (family + ".jsonl"), rows)
    print("Verified", family, len(rows), flush=True)


def audit(folder):
    seen = set()
    for family, (_, limit, timer) in SOURCES.items():
        rows = read_jsonl(folder / (family + ".jsonl"))
        for seed, r in zip(range(9000000, 9000006), rows, strict=True):
            tag = f"{family}_{seed}_r0"
            signals, stops = choices(r["commands"], limit, protocol())
            stops.update(historical=timer, deadline=limit)
            if r["tag"] != tag or r["signals"] != signals or stops != r["stops"] or tag in seen:
                raise ValueError(tag)
            seen.add(tag)
            for t in stops.values():
                b = r["holds"][str(t)]
                if (not b["prefix_exact"] or b["initial_fingerprint"] != r["initial"] or b["planned_stop"] != t
                        or b["pred_at_stop"] != (r["predicates"][b["steps"] - 1] == "1")
                        or b["forced_failure"] or b["steps"] != t or len(b["hold"]) != 100
                        or b["end"] != (b["hold"][-1] == "1")):
                    raise ValueError(tag)
        print(family)
        for name in rows[0]["stops"]:
            obs = [r["holds"][str(r["stops"][name])] for r in rows]
            print(name, sum(b["end"] for b in obs), "mean steps", round(sum(b["steps"] for b in obs)/6, 1),
                  "triggers", sum(r["signals"][name] is not None for r in rows) if name in signals else "-")
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=SOURCES)
    parser.add_argument("--folder", type=Path, default=ROOT / "calibration")
    args = parser.parse_args()
    if args.family:
        evaluate(args.family, args.folder)
    else:
        audit(args.folder)
