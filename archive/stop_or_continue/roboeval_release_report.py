"""Independently check the compact event archive and report fresh and transfer results separately."""

import csv
import json
from statistics import mean

import numpy as np

from roboeval_release import EARLY, ROOT, protocol, records
from roboeval_replication_report import check, paired
from roboeval_timing import FORCED_TERMINATIONS, read_jsonl, write_json


def recompute(row, cfg, limit):
    """Reconstruct close durations using previous open timestamps rather than the streaming loop."""
    commands = np.empty((row["count"], 2), dtype=int)
    prior = 0
    for step, pair in row["changes"]:
        check(prior < step <= len(commands) and (prior or step == 1) and len(pair) == 2
              and all(x in (0, 1) for x in pair), row["tag"])
        commands[step - 1:] = pair
        prior = step
    check(prior > 0, row["tag"])
    first = dict(first=None, history=None, both=None, floor=None)
    for i in range(1, len(commands)):
        for hand in range(2):
            if commands[i, hand] or not commands[i - 1, hand]:
                continue
            duration = []
            for col in range(2):
                opens = np.flatnonzero(commands[:i, col] == 0)
                duration.append(i - int(opens[-1]) - 1 if len(opens) else i)
            if duration[hand] < cfg["close_steps"]:
                continue
            both = not commands[i].any()
            allowed = dict(first=True, both=both, floor=i+1 >= cfg["floor"],
                           history=both or duration[hand] >= cfg["gap_steps"] + duration[1-hand])
            for name, ok in allowed.items():
                if ok and first[name] is None:
                    first[name] = i + 1
    check(row["triggers"] == first, row["tag"])
    stops = {k: min((t or limit) + cfg["settle"], limit) for k, t in first.items()}
    stops.update(immediate=first["history"] or limit, deadline=limit, timer=cfg["timer"])
    family = row["family"]
    judge = row["judge"]
    if family in cfg["fresh"]:
        stops["per_task"] = stops["first"] if family == "CubeHandover" else cfg["timer"]
        ts, lengths = judge["times"], judge["lengths"]
        check(len(ts) == len(lengths) == len(judge["requests"]) and ts[0] == 0
              and all(a+b == c for a, b, c in zip(ts, lengths, ts[1:]))
              and ts[-1] < len(commands) <= ts[-1]+lengths[-1], row["tag"])
        values = judge["values"]
        check([r[0] for r in values] == ts[:len(values)]
              and all(0 <= r[1] <= 1 and r[2] >= 0 and r[0]+lengths[j] <= limit
                      for j, r in enumerate(values)), row["tag"])
        trigger = next((i for i in range(1, len(values))
                        if min(values[i][1], values[i-1][1]) >= EARLY), None)
        if trigger is None:
            check(judge["trigger"] is None and len(values) == sum(t+k <= limit for t, k in zip(ts, lengths)), row["tag"])
            stops["robometer"] = limit
        else:
            check(judge["trigger"] == ts[trigger] and trigger == len(values) - 1, row["tag"])
            stops["robometer"] = ts[trigger+2] if trigger+2 < len(ts) else limit
    else:
        check(judge is None, row["tag"])
        stops["historical"] = cfg["archive"][family][2]
    check(stops == row["stops"], row["tag"])
    return stops


def validate(root, family, cfg):
    fresh = family in cfg["fresh"]
    folder = root / (family if fresh else "archive")
    protocol(folder / "protocol.json")
    if fresh:
        records(folder, family, cfg)
        limit, first = cfg["fresh"][family], cfg["start"]
        episodes = read_jsonl(folder / "episodes.jsonl")
    else:
        limit, first = cfg["archive"][family][1], 8000000
        episodes = read_jsonl(folder / f"{family}_episodes.jsonl")
    rows = [r for r in read_jsonl(folder / "release.jsonl") if r["family"] == family]
    expected = range(first, first + cfg["count"])
    for seed, row, ep in zip(expected, rows, sorted(episodes, key=lambda e: e["seed"]), strict=True):
        cont = ep["cont"]
        tag = f"{family}_{seed}_r0"
        check(row["tag"] == tag == cont["tag"] and row["seed"] == seed == ep["seed"]
              and ep["repeat"] == 0 and ep["family"] == family and cont["norm_steps"] == limit
              and row["count"] == min(ep["steps"], limit), tag)
        stops = recompute(row, cfg, limit)
        check(set(row["holds"]) == set(map(str, stops.values())), tag)
        for stop, b in row["holds"].items():
            check(b["initial_fingerprint"] == cont["init_hash"] and b["prefix_exact"]
                  and int(stop) == b["planned_stop"] and b["steps"] == min(ep["steps"], int(stop))
                  and b["pred_at_stop"] == (cont["succ"][b["steps"]-1] == "1"), tag)
            if b["forced_failure"]:
                check(ep["termination"] in FORCED_TERMINATIONS and not b["end"], tag)
            else:
                check(b["checkpoint_fingerprint"] and b["steps"] == int(stop)
                      and len(b["hold"]) == cfg["hold"] and b["end"] == (b["hold"][-1] == "1")
                      and b["all_hold"] == ("0" not in b["hold"]), tag)
        row["results"] = {k: row["holds"][str(v)] for k, v in stops.items()}
        row["first_success"] = cont["succ"][:limit].find("1") + 1 or None
        row["initial"] = cont["init_hash"]
    if fresh:
        seen = set()
        for directory in ("roboeval_replication_2026-12-14", "roboeval_timing_2026-12-14/genuine-chunk-development"):
            seen.update(e["cont"]["init_hash"] for e in read_jsonl(root.parent / directory / family / "episodes.jsonl"))
        seen.update(e["initial_fingerprint"] for e in read_jsonl(root.parent / "roboeval_timing_2026-12-14/split_ids.jsonl"))
        initials = {row["initial"] for row in rows}
        check(len(initials) == len(rows) and not (seen & initials), "Repeated initial state")
    return rows


def summarize(rows):
    result = {}
    for key in sorted(rows[0]["results"]):
        outcomes = [r["results"][key] for r in rows]
        result[key] = dict(n=len(rows), success=sum(b["end"] for b in outcomes),
                           all_hold=sum(b["all_hold"] is True for b in outcomes),
                           forced=sum(b["forced_failure"] for b in outcomes), steps=mean(b["steps"] for b in outcomes))
        if key in rows[0]["triggers"]:
            fired = [r for r in rows if r["triggers"][key] is not None]
            result[key].update(triggered=len(fired), triggered_success=sum(r["results"][key]["end"] for r in fired))
        if key == "robometer":
            result[key].update(triggered=sum(r["judge"]["trigger"] is not None for r in rows),
                               calls=mean(len(r["judge"]["values"]) for r in rows),
                               score_seconds=mean(sum(v[2] for v in r["judge"]["values"]) for r in rows))
    return result


def paired_outcomes(rows, left, right):
    """Count both directions of disagreement with the same scene and attempt."""
    counts = dict(both=0, left_only=0, right_only=0, neither=0)
    for r in rows:
        a, b = (r["results"][k]["end"] for k in (left, right))
        key = ("both" if b else "left_only") if a else ("right_only" if b else "neither")
        counts[key] += 1
    return counts


def diagnostics(rows):
    """Descriptive comparisons only. Never use the success predicate to choose a stop."""
    reached = [r for r in rows if r["first_success"] is not None]
    lost = [r for r in reached if not r["results"]["deadline"]["end"]]
    return dict(
        reached=len(reached), reached_but_lost_at_deadline_hold=len(lost),
        early_successes_in_lost_scenes={
            key: sum(r["results"][key]["end"] for r in lost) for key in rows[0]["results"]
        },
        history_stop_before_first=sum(r["stops"]["history"] < r["first_success"] for r in reached),
        accepted_at_first=sum(r["triggers"]["history"] == r["first_success"] for r in reached),
        immediate_vs_90=paired_outcomes(rows, "immediate", "timer"),
        immediate_vs_deadline=paired_outcomes(rows, "immediate", "deadline"),
        history_vs_deadline=paired_outcomes(rows, "history", "deadline"),
        history_vs_90=paired_outcomes(rows, "history", "timer"),
        history_vs_immediate=paired_outcomes(rows, "history", "immediate"),
        history_vs_reference=paired_outcomes(rows, "history",
            "per_task" if "per_task" in rows[0]["results"] else "historical"),
    )


def export(root, groups, name):
    keys = sorted(next(iter(groups.values()))[0]["results"])
    with (root / f"{name}.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["family", "seed", "first_success", "first_release", "accepted_release", *keys,
                      *(key + "_steps" for key in keys)])
        for family, rows in groups.items():
            for r in rows:
                out.writerow([family, r["seed"], r["first_success"], r["triggers"]["first"], r["triggers"]["history"],
                              *(int(r["results"][k]["end"]) for k in keys), *(r["results"][k]["steps"] for k in keys)])


def report(root=ROOT):
    cfg = protocol(root / "protocol.json")
    fresh = {f: validate(root, f, cfg) for f in cfg["fresh"]}
    archive = {f: validate(root, f, cfg) for f in cfg["archive"]}
    rows = sum(fresh.values(), [])
    metrics = {k: summarize(v) for k, v in {**fresh, "pooled": rows, **archive}.items()}
    contrasts = {k: paired(fresh, "history", k, seed=cfg["start"]) for k in metrics["pooled"] if k != "history"}
    detail = {f: diagnostics(rs) for f, rs in {**fresh, **archive}.items()}
    write_json(root / "metrics.json", dict(metrics=metrics, primary=contrasts["per_task"],
                                           history_minus=contrasts, diagnostics=detail))
    export(root, fresh, "fresh")
    export(root, archive, "transfer")
    for family, m in metrics.items():
        print(family, {k: (v["success"], round(v["steps"], 2), v.get("triggered")) for k,v in m.items()})
    print("Paired differences", contrasts)


if __name__ == "__main__":
    report()
