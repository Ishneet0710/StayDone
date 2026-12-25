"""Post-hoc stress test of immediate release, two simple guards and fixed delays on train traces."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from roboeval_release import ROOT, protocol, select
from roboeval_release_check import choices
from roboeval_timing import FORCED_TERMINATIONS, Start, read_jsonl, replay_branch, write_jsonl

SOURCES = {
    "CubeHandover": (90008, 400, 90), "StackTwoBlocks": (90039, 400, 90),
    "PickSingleBookFromTable": (90012, 300, 120), "LiftTray": (90041, 200, 170),
    "LiftPot": (90016, 200, 110), "StackSingleBookShelf": (90748, 800, 470),
    "PackBox": (90043, 400, 400), "RotateValve": (90022, 400, 350),
}


def plan(commands, limit, timer):
    cfg = protocol()
    signals, _ = choices(commands, limit, cfg)
    _, stops = select(commands, cfg, limit)
    if stops["immediate"] != (signals["original"] or limit):
        raise ValueError("Inconsistent history event")
    t = signals["combined"] or limit
    return dict(deadline=limit, timer=timer, immediate=stops["immediate"],
                initial_guard=limit if any(commands[0]) else stops["immediate"],
                transition_only=signals["transition"] or limit,
                guarded=t, plus_one=min(t+1, limit), plus_three=min(t+3, limit), plus_five=min(t+5, limit))


def run(family, folder):
    import replay_lib
    source, limit, timer = SOURCES[family]
    path = Path.cwd() / f"runs/roboeval-collection-{source}.pbs201/train"
    env = replay_lib.make_envs_factory()(family)
    rows = []
    episodes = sorted(read_jsonl(path / "episodes.jsonl"), key=lambda x: x["seed"])
    for seed, ep in zip(range(8000000, 8000016), episodes, strict=True):
        tag = f"{family}_{seed}_r0"
        c = ep["cont"]
        if (ep["family"], ep["seed"], ep["repeat"], c["norm_steps"], c["tag"]) != (family, seed, 0, limit, tag):
            raise ValueError(tag)
        start = Start(family, "train", seed, tag, str(path), limit, "", ep["termination"], c["init_hash"])
        with np.load(path / "trace" / (tag + ".npz")) as trace:
            actions, reference = trace["actions"], trace["succ"]
        if (len(actions) != len(reference) or len(actions) < limit and start.termination not in FORCED_TERMINATIONS
                or not np.isin(actions[:, 12:14], (0, 1)).all()):
            raise ValueError(tag)
        commands = actions[:limit, 12:14].astype(int).tolist()
        stops = plan(commands, limit, timer)
        holds = {str(t): replay_branch(env, start, actions, reference, t, t) for t in sorted(set(stops.values()))}
        if not all(b["prefix_exact"] for b in holds.values()):
            raise ValueError(f"Replay mismatch for {tag}")
        rows.append(dict(tag=tag, initial=c["init_hash"], commands=commands, termination=ep["termination"],
                         stops=stops, holds=holds, predicates=c["succ"][:limit]))
    write_jsonl(folder / (family + ".jsonl"), rows)
    print("Verified", family, len(rows), flush=True)


def audit(folder):
    tables = {}
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if (folder / "driver.sha256").read_text().split()[0] != source:
        raise ValueError("Driver differs from cluster copy")
    for family, (_, limit, timer) in SOURCES.items():
        rows = read_jsonl(folder / (family + ".jsonl"))
        for seed, row in zip(range(8000000, 8000016), rows, strict=True):
            tag = f"{family}_{seed}_r0"
            stops = plan(row["commands"], limit, timer)
            if (row["tag"] != tag or stops != row["stops"] or set(map(str, stops.values())) != set(row["holds"])
                    or len(row["commands"]) != len(row["predicates"])):
                raise ValueError(tag)
            for t in set(stops.values()):
                b = row["holds"][str(t)]
                if (not b["prefix_exact"] or b["initial_fingerprint"] != row["initial"] or b["planned_stop"] != t
                        or b["steps"] != min(t, len(row["commands"]))
                        or b["pred_at_stop"] != (row["predicates"][b["steps"]-1] == "1")):
                    raise ValueError(tag)
                if b["forced_failure"]:
                    if row["termination"] not in FORCED_TERMINATIONS or b["end"]:
                        raise ValueError(tag)
                elif (b["steps"] != t or not b["checkpoint_fingerprint"] or len(b["hold"]) != 100
                      or b["end"] != (b["hold"][-1] == "1") or b["all_hold"] != ("0" not in b["hold"])):
                    raise ValueError(tag)
        table = {}
        timer_holds = [r["holds"][str(timer)] for r in rows]
        for k in rows[0]["stops"]:
            obs = [r["holds"][str(r["stops"][k])] for r in rows]
            early = [b for b in obs if b["planned_stop"] < limit and not b["forced_failure"]]
            diffs = Counter(int(b["end"])-int(t["end"]) for b,t in zip(obs,timer_holds,strict=True))
            table[k] = dict(success=sum(b["end"] for b in obs), mean_steps=mean(b["steps"] for b in obs),
                            wins_vs_timer=diffs[1], losses_vs_timer=diffs[-1],
                            early=len(early), early_success=sum(b["end"] for b in early),
                            forced=sum(b["forced_failure"] for b in obs))
        tables[family] = table
        print(family, {k: (v["success"], v["early"], round(v["mean_steps"],1)) for k,v in table.items()})
    (folder / "summary.json").write_text(json.dumps(tables, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "guard")
    parser.add_argument("--family", choices=SOURCES)
    args = parser.parse_args()
    run(args.family, args.folder) if args.family else audit(args.folder)
