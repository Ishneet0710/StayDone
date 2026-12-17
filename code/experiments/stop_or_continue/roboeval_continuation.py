"""Exploratory continuations of the locked one-chunk development experiment."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from roboeval_pending_development import FAMILIES, starts
from roboeval_timing import FORCED_TERMINATIONS, TARGET_STOP_FRACTION, read_jsonl, replay_branch, write_jsonl


def continuation_stop(row, plan, actions, termination, chunks=3):
    """Replay actual execution intervals, capped by the task budget."""
    step, deadline = row["t"], row["deadline"]
    if not row["K"]:
        if step != deadline:
            raise ValueError("Expected a shared deadline fallback")
        return deadline
    times, intervals, commands = plan["t"], plan["K"], plan["pending_actions"]
    index, = np.flatnonzero(times == step)
    if intervals[index] != row["K"]:
        raise ValueError("First interval differs from the locked decision")
    for i in range(index, index + chunks):
        if step >= deadline:
            return deadline
        if step >= len(actions) and termination in FORCED_TERMINATIONS:
            return len(actions)
        if i >= len(times) or times[i] != step or intervals[i] <= 0:
            raise ValueError("Missing continuous logged policy response")
        end = min(deadline, step + int(intervals[i]))
        issued = actions[step:end]
        np.testing.assert_array_equal(issued, commands[i, :len(issued)])
        if end > len(actions) and termination not in FORCED_TERMINATIONS:
            raise ValueError("Unexplained truncated execution")
        step = end
    return step


def replay(run, family):
    import replay_lib

    env = replay_lib.make_envs_factory()(family)
    output = []
    for start, pair in zip(starts(run, family), read_jsonl(run / "genuine_pairs.jsonl"), strict=True):
        if pair["tag"] != start.tag or pair["deadline"] != start.deadline or pair["excluded"]:
            raise ValueError(f"Expected a verified primary pair for {start.tag}")
        with np.load(run / "trace" / f"{start.tag}.npz", allow_pickle=False) as trace:
            actions, reference = trace["actions"], trace["succ"]
        with np.load(run / "plans" / f"{start.tag}.npz", allow_pickle=False) as plan:
            third = continuation_stop(pair, plan, actions, start.termination)
        t = pair["t"]

        def branch(stop, checkpoint):
            result = replay_branch(env, start, actions, reference, stop, checkpoint)
            if not result["prefix_exact"]:
                raise ValueError(f"Failed reproduction at {stop} for {start.tag}")
            return result

        deadline = branch(start.deadline, t)
        three = deadline if third == start.deadline else branch(third, t)
        for result in (deadline, three):
            if result["checkpoint_fingerprint"] != pair["now"]["checkpoint_fingerprint"]:
                raise ValueError(f"Checkpoint mismatch for {start.tag}")
        if not pair["K"] and deadline != pair["now"]:
            raise ValueError(f"Fallback did not reproduce for {start.tag}")
        timer = round(start.deadline * TARGET_STOP_FRACTION)
        output.append(dict(tag=start.tag, t=t, K=pair["K"], three=three, deadline=deadline,
                           timer_60=branch(timer, timer)))
        print(start.tag, [x["end"] for x in (pair["now"], pair["wait"], three, deadline)], flush=True)
    write_jsonl(run / "continuations.jsonl", output)


def controls(run, family):
    """Check intermediate waits, absolute endpoints and matched action-step timers."""
    import replay_lib

    env = replay_lib.make_envs_factory()(family)
    pairs = read_jsonl(run / "genuine_pairs.jsonl")
    extended = read_jsonl(run / "continuations.jsonl")
    records = list(zip(starts(run, family), pairs, extended, strict=True))
    rows = []
    for start, pair, more in records:
        if pair["tag"] != start.tag or more["tag"] != start.tag or pair["excluded"]:
            raise ValueError(f"Invalid development pair for {start.tag}")
        with np.load(run / "trace" / f"{start.tag}.npz", allow_pickle=False) as trace:
            actions, reference = trace["actions"], trace["succ"]
        with np.load(run / "plans" / f"{start.tag}.npz", allow_pickle=False) as plan:
            second = continuation_stop(pair, plan, actions, start.termination, 2)
        third = more["three"]["planned_stop"]
        row = {"tag": start.tag}
        for key, stop in (("now", pair["t"]), ("wait", pair["t"] + pair["K"]), ("two", second)):
            branch = replay_branch(env, start, actions, reference, stop, pair["t"], third - stop)
            if not branch["prefix_exact"] or branch["checkpoint_fingerprint"] != pair["now"]["checkpoint_fingerprint"]:
                raise ValueError(f"Invalid {key} fork for {start.tag}")
            if key != "two" and any(v != pair[key][k] for k, v in branch.items() if k != "common_end"):
                raise ValueError(f"Failed to reproduce {key} for {start.tag}")
            row[key] = branch
        rows.append(row)

    timers = {key: round(mean(r[key]["steps"] for r in (extended if key == "three" else rows)))
              for key in ("now", "wait", "two", "three")}
    for (start, _, _), row in zip(records, rows, strict=True):
        with np.load(run / "trace" / f"{start.tag}.npz", allow_pickle=False) as trace:
            actions, reference = trace["actions"], trace["succ"]
        for key, stop in timers.items():
            timer = replay_branch(env, start, actions, reference, stop, stop)
            if not timer["prefix_exact"]:
                raise ValueError(f"Timer failed to reproduce at {stop} for {start.tag}")
            row["timer_" + key] = timer
        print(start.tag, "two", row["two"]["end"], "timers", timers, flush=True)
    write_jsonl(run / "controls.jsonl", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    if args.controls:
        controls(args.run, args.family)
    else:
        replay(args.run, args.family)
