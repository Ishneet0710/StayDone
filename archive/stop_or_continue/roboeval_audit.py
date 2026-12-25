"""Recompute the two-task development comparison from the small archived results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from roboeval_pending_development import FAMILIES, SEEDS, THRESHOLD, starts
from roboeval_timers import GRID, fit
from roboeval_timing import FORCED_TERMINATIONS, HOLD_STEPS, bootstrap_difference, outcome_counts, read_jsonl

DEFAULT = Path(__file__).parent / "results/roboeval_timing_2026-12-14/genuine-chunk-development"
HORIZONS = ("now", "wait", "two", "three")
TIMERS = tuple("timer_" + key for key in HORIZONS)
SIMPLE = ("historical", "shared", "per_task")


def require(ok, label):
    if not ok:
        raise ValueError(f"Invalid development evidence for {label}")


def verify_timers(root, family, rows):
    config = json.loads((root / "timers/timer_config.json").read_text())
    expected = [f"{task}_{seed}_r0" for task in FAMILIES for seed in range(9000000, 9000006)]
    require(sorted(config["source_tags"]) == sorted(expected) and config["grid"] == list(GRID), "timer split")
    counts = config["predicate_counts"]
    for task in FAMILIES:
        require(len(counts[task]) == len(GRID) and all(0 <= n <= 6 for n in counts[task]), task)
    times = dict(historical=90, shared=fit([a + b for a, b in zip(*(counts[t] for t in FAMILIES))]),
                 per_task=fit(counts[family]))
    require(times["historical"] == config["historical"] and times["shared"] == config["shared"]
            and times["per_task"] == config["per_task"][family], "timer choices")
    records = read_jsonl(root / "timers" / f"{family}.jsonl")
    for r, record in zip(rows, records, strict=True):
        require(r["tag"] == record["tag"], r["tag"])
        for key, t in times.items():
            b = record[key]
            require(b["prefix_exact"] and b["initial_fingerprint"] == r["now"]["initial_fingerprint"]
                    and b["steps"] == b["planned_stop"] == t and not b["forced_failure"]
                    and len(b["hold"]) == HOLD_STEPS and b["end"] == (b["hold"][-1] == "1"), r["tag"])
            r[key] = b


def verify_controls(run, valid):
    controls = read_jsonl(run / "controls.jsonl")
    for row, checks in zip(valid, controls, strict=True):
        tag = row["tag"]
        require(checks["tag"] == tag, tag)
        for key in ("now", "wait"):
            require(all(v == checks[key][k] for k, v in row[key].items() if k != "common_end"), tag)
        require(row["wait"]["planned_stop"] <= checks["two"]["planned_stop"]
                <= row["three"]["planned_stop"] <= row["deadline"]["planned_stop"], tag)
        require(checks["two"]["checkpoint_fingerprint"] == row["now"]["checkpoint_fingerprint"], tag)
        for key in ("two", *TIMERS):
            b = checks[key]
            require(b["prefix_exact"] and b["initial_fingerprint"] == row["now"]["initial_fingerprint"]
                    and b["steps"] == b["planned_stop"] and not b["forced_failure"]
                    and len(b["hold"]) == HOLD_STEPS and b["end"] == (b["hold"][-1] == "1"), tag)
            row[key] = b
        row["common_three"] = {k: checks[k]["common_end"] for k in ("now", "wait", "two")}
        row["common_three"]["three"] = row["three"]["end"]
    for key, timer in zip(HORIZONS, TIMERS):
        target = round(mean(r[key]["steps"] for r in valid))
        require(all(r[timer]["steps"] == target for r in valid), timer)


def verify_task(root, family, early=False):
    collection = root / family
    run = root / "early" / family if early else collection
    source = root.parent / "confirmed-trigger/locked_config.json"
    config = json.loads((run / "locked_development.json").read_text())
    manifest = json.loads((collection / "manifest.json").read_text())
    require(manifest["family"] == family and manifest["scenes"] == list(SEEDS)
            and manifest["roboeval_solution_git"] == "05b530d8c6e9686002136f94241d428d90ef78ca"
            and manifest["roboeval_policy_checkpoint"] == "2bc39d46f595713c9e2f97007b4267473c01ca14"
            and manifest["split"] == manifest["protocol"] == "development"
            and manifest["repeats"] == 1 and manifest["collection_horizon_multiplier"] == 1
            and manifest["recorder_sha256"] == hashlib.sha256(
                Path(__file__).with_name("roboeval_plan_log.py").read_bytes()).hexdigest(), family)
    floor = 0 if early else 0.4
    require(config["threshold"] == THRESHOLD and config["consecutive_readings"] == 2
            and config["minimum_deadline_fraction"] == floor and config["frozen_before_scoring"]
            and ("sensitivity" in config) == early
            and config["seeds_per_family"] == list(SEEDS)
            and config["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
            and config["source_calibration_tags"] == json.loads(source.read_text())["calibration_tags"]
            and len(set(config["source_calibration_tags"])) == 18, "calibration")
    episodes = read_jsonl(collection / "episodes.jsonl")
    require(all(e["repeat"] == 0 for e in episodes), "repeats")
    decisions = read_jsonl(run / "decisions.jsonl")
    pairs = read_jsonl(run / "genuine_pairs.jsonl")
    extra = run / "continuations.jsonl"
    extended = read_jsonl(extra) if extra.exists() else [None] * len(pairs)
    valid = []
    for seed, start, decision, pair, more in zip(SEEDS, starts(collection, family), decisions, pairs, extended, strict=True):
        tag = f"{family}_{seed}_r0"
        require(seed == start.seed == pair["scene"] and tag == pair["tag"] == start.tag == decision["tag"]
                and family == pair["family"] and start.deadline == pair["deadline"]
                and all(pair[key] == value for key, value in decision.items()), tag)
        now, wait = pair["now"], pair["wait"]
        t, k = pair["t"], pair["K"]
        if k == 0:
            require(t == start.deadline and now == wait and pair["trigger"] == "deadline_fallback", tag)
        else:
            require(pair["trigger"] == "confirmed_robometer" and pair["score_calls"] >= 2
                    and t > 0 and t >= floor * start.deadline and k > 0 and t + k <= start.deadline, tag)
        require(pair["pending_plan_available"] == bool(k)
                and now["planned_stop"] == t and wait["planned_stop"] == t + k, tag)
        exact = (now["prefix_exact"] and wait["prefix_exact"]
                 and now["checkpoint_fingerprint"] == wait["checkpoint_fingerprint"])
        require(exact == (not pair["excluded"]), tag)
        if not exact:
            print(f"Excluded {tag}")
            continue
        if k:
            require(bool(now["checkpoint_fingerprint"]), tag)
        branches = [now, wait]
        if more is not None:
            require((tag, t, k) == (more["tag"], more["t"], more["K"])
                    and more["deadline"]["planned_stop"] == start.deadline
                    and more["timer_60"]["planned_stop"] == round(.6 * start.deadline), tag)
            for key in ("three", "deadline"):
                require(more[key]["checkpoint_fingerprint"] == now["checkpoint_fingerprint"], tag)
                if k == 0:
                    require(more[key] == now, tag)
            branches.extend(more[key] for key in ("three", "deadline", "timer_60"))
            for key in ("three", "deadline", "timer_60"):
                pair[key] = more[key]
        for b in branches:
            require(b["prefix_exact"] and b["initial_fingerprint"] == start.initial_fingerprint, tag)
            if b["forced_failure"]:
                require(start.termination in FORCED_TERMINATIONS and not b["end"] and not b["common_end"]
                        and b["steps"] <= b["planned_stop"], tag)
            else:
                require(b["steps"] == b["planned_stop"] and len(b["hold"]) == HOLD_STEPS
                        and b["end"] == (b["hold"][-1] == "1"), tag)
        print(tag, t, k, [int(b["end"]) for b in branches], [b["steps"] for b in branches],
              start.termination, "forced" if any(b["forced_failure"] for b in branches) else "")
        valid.append(pair)
    metrics = json.loads((run / "genuine_metrics.json").read_text())
    counts = outcome_counts(valid)
    require(metrics["planned"] == len(SEEDS) and metrics["valid"] == len(valid)
            and metrics["triggered"] == sum(bool(r["K"]) for r in valid)
            and counts == tuple(metrics[k] for k in ("both", "now_only", "wait_only", "neither"))
            and outcome_counts(valid, "common_end") == tuple(metrics["common_endpoint_counts"])
            and metrics["within_task_oracle_gain_over_fixed"] == (min(counts[1:3]) / len(valid) if valid else None),
            "task metrics")
    if (run / "controls.jsonl").exists():
        verify_controls(run, valid)
    if (root / "timers/timer_config.json").exists():
        verify_timers(root, family, valid)
    traces = {e["cont"]["tag"]: e["cont"]["succ"] for e in episodes}
    for r in valid:
        for key in (*HORIZONS, "deadline", "timer_60", *TIMERS, *SIMPLE):
            if key in r:
                b = r[key]
                require(b["pred_at_stop"] == (traces[r["tag"]][b["steps"] - 1] == "1"), r["tag"])
    return valid


def summarize(groups, keys):
    total, best_fixed, best_oracle = 0, 0, 0
    for family, rows in groups.items():
        if not rows:
            continue
        scores = [sum(r[key]["end"] for r in rows) for key in keys]
        oracle = sum(any(r[key]["end"] for key in keys) for r in rows)
        total += len(rows)
        best_fixed += max(scores)
        best_oracle += oracle
        print(family, len(rows), "triggered", sum(bool(r["K"]) for r in rows),
              "primary", outcome_counts(rows), "common", outcome_counts(rows, "common_end"))
        for key in keys:
            print(key, sum(r[key]["end"] for r in rows), "mean steps", mean(r[key]["steps"] for r in rows))
        print("oracle", oracle, "best fixed", max(scores))
    require(total > 0, "no valid starts")
    print(keys, "verified", total, "oracle", best_oracle, "task fixed", best_fixed,
          "gain pp", 100 * (best_oracle - best_fixed) / total)
    return best_oracle - best_fixed, total


def compare(groups, first, second):
    pairs = [[dict(now=r[first], wait=r[second]) for r in rows] for rows in groups.values()]
    low, high = bootstrap_difference(pairs)
    print(second, "minus", first, [outcome_counts(p) for p in pairs],
          f"95% paired interval [{low:.2%}, {high:.2%}]")


def export_table(groups, path):
    keys = (*HORIZONS, "deadline", "timer_60", *TIMERS)
    if all("historical" in r for rows in groups.values() for r in rows):
        keys += SIMPLE
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task", "seed", "t", "K", *keys, *(key + "_steps" for key in keys),
                         *(key + "_at_three_endpoint" for key in HORIZONS)])
        for family, rows in groups.items():
            for r in rows:
                writer.writerow([family, r["scene"], r["t"], r["K"], *(int(r[key]["end"]) for key in keys),
                                 *(r[key]["steps"] for key in keys), *(int(r["common_three"][k]) for k in HORIZONS)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--early", action="store_true", help="Audit the separate no-floor sensitivity")
    args = parser.parse_args()
    groups = {family: verify_task(args.root, family, args.early) for family in FAMILIES}
    summarize(groups, ["now", "wait"])
    compare(groups, "now", "wait")
    if all("three" in r for rows in groups.values() for r in rows):
        summarize(groups, ["now", "wait", "three", "deadline"])
        compare(groups, "wait", "three")
    if all("two" in r for rows in groups.values() for r in rows):
        summarize(groups, [*HORIZONS, "deadline"])
        summarize(groups, [*HORIZONS, "deadline", "timer_60", *TIMERS])
        for key, timer in zip(HORIZONS, TIMERS):
            compare(groups, timer, key)
            changed = [r["tag"] for rows in groups.values() for r in rows if r[key]["end"] != r["common_three"][key]]
            print(key, "outcome changes at three-chunk endpoint", changed)
        if all("historical" in r for rows in groups.values() for r in rows):
            summarize(groups, SIMPLE)
            for key in SIMPLE:
                compare(groups, key, "two")
        if args.csv:
            export_table(groups, args.csv)
