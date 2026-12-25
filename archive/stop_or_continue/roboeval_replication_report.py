"""Validate the fresh branch records locally and compute paired differences."""

import argparse
import csv
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

from roboeval_replication import ROOT, RULES, WAITS, costs, decide, protocol, starts
from roboeval_timing import FORCED_TERMINATIONS, read_jsonl, write_json


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate(run, family):
    cfg = protocol(run / "protocol.json")
    records = starts(run, cfg)
    episodes = {ep["cont"]["tag"]: ep for ep in read_jsonl(run / "episodes.jsonl")}
    rows = read_jsonl(run / "replication.jsonl")
    for start, row in zip(records, rows, strict=True):
        tag = start.tag
        check(start.family == family and tag == row["tag"], tag)
        ep = episodes[tag]
        times, lengths = np.asarray(row["times"]), np.asarray(row["lengths"])
        n = len(times)
        check(n == len(row["requests"]) == len(lengths) == ep["policy_calls"], tag)
        check(times[0] == 0 and np.all(lengths > 0) and np.array_equal(times[1:], (times + lengths)[:-1])
              and times[-1] < ep["steps"] <= times[-1] + lengths[-1], tag)
        evidence = row["score_trace"]
        scores = np.asarray(evidence["scores"])
        check(evidence["tag"] == tag and evidence["times"] == times[:len(scores)].tolist()
              and len(scores) == len(evidence["seconds"]) and np.all((0 <= scores) & (scores <= 1)), tag)
        actions = np.zeros((ep["steps"], 14))
        actions[:, 12:14] = row["gripper_commands"]
        policy = np.asarray(row["policy"]) if row["policy"] is not None else np.full(n, np.nan)
        check(len(policy) == n and (row["policy"] is None or np.all((0 <= policy) & (policy <= 1))), tag)
        stops, triggers = decide(cfg, family, times, lengths, actions, policy, scores)
        check(row["triggers"] == triggers and set(stops) == set(row["results"]), tag)
        check(len(scores) == (int(sum(times + lengths <= start.deadline)) if triggers["late"] is None
                              else triggers["late"] + 1), tag)
        fingerprints = {row["results"][k]["checkpoint_fingerprint"] for k in WAITS}
        check(len(fingerprints) == 1 and (None not in fingerprints or triggers["early"] is None), tag)
        seen = {}
        for key, b in row["results"].items():
            check(b["prefix_exact"] and b["initial_fingerprint"] == start.initial_fingerprint, tag)
            check(b["planned_stop"] == stops[key] and b["steps"] == min(stops[key], ep["steps"]), tag)
            check(b["pred_at_stop"] == (ep["cont"]["succ"][b["steps"] - 1] == "1"), tag)
            if b["forced_failure"]:
                check(start.termination in FORCED_TERMINATIONS and not b["end"] and not b["common_end"], tag)
            else:
                check(b["steps"] == b["planned_stop"] and len(b["hold"]) == cfg["hold_steps"]
                      and b["end"] == (b["hold"][-1] == "1") and b["all_hold"] == ("0" not in b["hold"]), tag)
            check(seen.setdefault(b["steps"], b["hold"]) == b["hold"], tag)
            expected = costs(key, b, triggers, times, row["requests"], evidence["seconds"], cfg)
            check(all(b[k] == v for k, v in expected.items()), tag)
        if triggers["early"] is None:
            check(all(stops[k] == start.deadline for k in WAITS), tag)
        row["family"] = family
        row["seed"] = start.seed
        row["first_success"] = ep["cont"]["first_success"]
        row["termination"] = start.termination
    check(len({rec.initial_fingerprint for rec in records}) == len(records), "Duplicate initial state")
    return rows


def paired(groups, candidate, baseline, seed=8300000):
    rng = np.random.default_rng(seed)
    differences = []
    samples = []
    for rows in groups.values():
        delta = np.array([int(r["results"][candidate]["end"]) - int(r["results"][baseline]["end"])
                          for r in rows])
        differences.extend(delta.tolist())
        samples.append(rng.choice(delta, size=(10000, len(rows)), replace=True).mean(axis=1))
    wins, losses = differences.count(1), differences.count(-1)
    discordant = wins + losses
    p = min(1.0, 2 * sum(comb(discordant, k) for k in range(min(wins, losses) + 1)) / (2 ** discordant))
    interval = np.quantile(np.mean(samples, axis=0), [.025, .975])
    return dict(wins=wins, losses=losses, ties=len(differences) - discordant,
                delta_pp=100 * mean(differences), ci_pp=(100 * interval).tolist(), p=p)


def summary(rows, keys):
    counts = {}
    for key in keys:
        outcomes = [r["results"][key] for r in rows]
        counts[key] = dict(success=sum(b["end"] for b in outcomes), n=len(outcomes),
                           all_hold=sum(b["all_hold"] is True for b in outcomes),
                           forced=sum(b["forced_failure"] for b in outcomes),
                           **{k: mean(b[k] for b in outcomes) for k in
                              ("steps", "requests", "request_s", "scores", "score_s")})
    return counts


def opportunity(groups, keys, field="end"):
    result = {}
    for family, rows in groups.items():
        fixed = {k: sum(r["results"][k][field] for r in rows) for k in keys}
        oracle = sum(any(r["results"][k][field] for k in keys) for r in rows)
        result[family] = dict(fixed=fixed, best=max(fixed.values()), oracle=oracle, extra=oracle - max(fixed.values()))
    return result


def report(root):
    cfg = protocol(root / "protocol.json")
    groups = {f: validate(root / f, f) for f in cfg["tasks"]}
    rows = sum(groups.values(), [])
    keys = [k for k in RULES if all(k in r["results"] for r in rows)]
    check(set(RULES) - set(keys) <= {"policy"}, "Missing comparison")
    results = {
        "n": len(rows), "first_success": sum(r["first_success"] is not None and r["first_success"] > 0 for r in rows),
        "jobs": {f: json.loads((root / f / "manifest.json").read_text())["job"] for f in groups},
        "sha256": {f + "/" + p.name: sha256(p.read_bytes()).hexdigest() for f in groups
                   for p in (root / f).iterdir() if p.suffix in (".json", ".jsonl")},
        "metrics": {f: summary(group, keys) for f, group in {**groups, "pooled": rows}.items()},
        "triggers": {f: {k: sum(r["triggers"][k] is not None for r in group) for k in rows[0]["triggers"]}
                     for f, group in groups.items()},
        "primary": paired(groups, "two", "timer"),
        "two_vs_shared": paired(groups, "two", "shared"),
        "shared_vs_deadline": paired(groups, "shared", "deadline"),
        "timing_diagnostics": {
            f: {
                "release_step_minus_first_success": [
                    r["triggers"]["release"] - r["first_success"] for r in group
                    if r["triggers"]["release"] is not None and r["first_success"] is not None
                ],
                "policy_stops_before_first_success": sum(
                    r["results"]["policy"]["steps"] < r["first_success"] for r in group
                    if "policy" in r["results"] and r["first_success"] is not None
                ),
            } for f, group in groups.items()
        },
        "alternative_vs_timer": {k: paired(groups, k, "timer") for k in keys if k != "timer"},
        "one_chunk": opportunity(groups, ("now", "one")),
        "all_waits": opportunity(groups, WAITS),
        "common_endpoint": opportunity(groups, WAITS, "common_end"),
        "common_changes": {k: [r["tag"] for r in rows if r["results"][k]["end"] != r["results"][k]["common_end"]]
                           for k in WAITS},
    }
    write_json(root / "metrics.json", results)
    with (root / "scenes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task", "seed", "first_success", "termination", *keys, *(k + "_steps" for k in keys)])
        for r in rows:
            writer.writerow([r["family"], r["seed"], r["first_success"], r["termination"],
                             *(int(r["results"][k]["end"]) for k in keys), *(r["results"][k]["steps"] for k in keys)])
    print("Primary", results["primary"])
    print("Triggers", results["triggers"])
    for key in keys:
        values = results["metrics"]["pooled"][key]
        print(key, [results["metrics"][f][key]["success"] for f in groups], values)
    print("Opportunity", results["all_waits"])
    print("At common time", results["common_changes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    report(parser.parse_args().root)
