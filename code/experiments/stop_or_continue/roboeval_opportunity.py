"""Summarize the train-only time and gripper choices and verify privileged first-success forks."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from roboeval_guard import ROOT, SOURCES
from roboeval_timing import FORCED_TERMINATIONS, HOLD_STEPS, STEPS_PER_SECOND, read_jsonl, write_json


def check(test, label):
    if not test:
        raise ValueError(label)


def outcome(row, key):
    return row["holds"][str(row["stops"][key])]


def count_pairs(pairs):
    counts = Counter(("both" if y else "now_only") if x else ("later_only" if y else "neither")
                     for x, y in pairs)
    return {key: counts[key] for key in ("both", "now_only", "later_only", "neither")}


def summarize_rules(rows):
    methods = {}
    for key in rows[0]["stops"]:
        obs = [outcome(r, key) for r in rows]
        methods[key] = dict(success=sum(b["end"] for b in obs), mean_steps=mean(b["steps"] for b in obs),
                            all_hold=sum(b["all_hold"] for b in obs), forced=sum(b["forced_failure"] for b in obs))
    return methods


def opportunity(rows, keys):
    """In-sample upper bounds on success for a given choice set. No step penalty."""
    y = [[int(outcome(r, k)["end"]) for k in keys] for r in rows]
    fixed = max(map(sum, zip(*y)))
    oracle = sum(map(max, y))
    return dict(best_fixed=fixed, oracle=oracle, gap=oracle-fixed)


def rule_contrasts(data):
    rows = sum(data.values(), [])
    methods = summarize_rules(rows)
    result = dict(n=len(rows), methods=methods, task_details={})
    t, g = "timer", "guarded"
    for name, group in data.items():
        across = count_pairs((outcome(r, g)["end"], outcome(r, t)["end"]) for r in group)
        result["task_details"][name] = dict(guard_vs_timer=across)
    for label, keys in (("guard_or_timer", (g, t)), ("guard_delays", (g, "plus_one", "plus_three", "plus_five"))):
        limits = {f: opportunity(v, keys) for f, v in data.items()}
        result[label] = dict(pooled=opportunity(rows, keys), tasks=limits,
                             per_task_fixed=sum(o["best_fixed"] for o in limits.values()),
                             extra_within_task=sum(o["gap"] for o in limits.values()))
    # Exploratory known-task baseline. Select using only the other 15 row outcomes in that task.
    # A tie uses the timer. Neither rule's own thresholds are refitted in this calculation.
    selected = []
    for group in data.values():
        delta = [int(outcome(r, g)["end"])-int(outcome(r, t)["end"]) for r in group]
        for i, r in enumerate(group):
            key = g if sum(delta)-delta[i] > 0 else t
            selected.append(outcome(r, key))
    result["leave_one_scene_out"] = dict(success=sum(b["end"] for b in selected),
                                         mean_steps=mean(b["steps"] for b in selected))
    return result


def verify_pair(r, src):
    tag = src["tag"]
    pred = src["predicates"]
    at = pred.find("1") + 1
    limit = src["stops"]["deadline"]
    window = STEPS_PER_SECOND
    check((r["tag"], r["initial"], r["termination"], r["at"]) ==
          (tag, src["initial"], src["termination"], at or None), tag)
    reason = "unreached" if not at else "outside_budget" if at + window > limit else None
    check(reason == r["reason"], tag)
    if reason:
        check(all(r[k] is None for k in ("now", "later", "executed")), tag)
        return
    a, b = r["now"], r["later"]
    check(a["checkpoint_fingerprint"] and a["checkpoint_fingerprint"] == b["checkpoint_fingerprint"]
          and not a["forced_failure"] and a["pred_at_stop"], tag)
    for branch, step in ((a, at), (b, at+window)):
        check(branch["initial_fingerprint"] == src["initial"] and branch["prefix_exact"]
              and branch["planned_stop"] == step and branch["steps"] == min(step, len(pred))
              and branch["pred_at_stop"] == (pred[branch["steps"]-1] == "1"), tag)
        if branch["forced_failure"]:
            check(src["termination"] in FORCED_TERMINATIONS and branch["steps"] == len(pred)
                  and branch["hold"] is None and not any(branch[k] for k in ("end","common_end","all_hold")), tag)
        else:
            s = branch["hold"]
            check(len(s) == HOLD_STEPS and set(s) <= set("01") and branch["steps"] == step
                  and branch["end"] == (s[-1] == "1") and branch["all_hold"] == ("0" not in s), tag)
        if str(step) in src["holds"]:
            check(all(branch[k] == src["holds"][str(step)][k] for k in
                      ("hold", "steps", "end", "forced_failure", "pred_at_stop")), tag)
    expected = pred[at:at+window]
    if b["forced_failure"]:
        expected = pred[at:len(pred)-1].ljust(window, "0")
    check(r["executed"] == expected and len(expected) == window and b["common_end"] == b["end"], tag)


def first_stats(rows):
    window = STEPS_PER_SECOND
    valid = [r for r in rows if r["reason"] is None]
    metrics = dict(n=len(rows), reached=sum(r["at"] is not None for r in rows), valid=len(valid),
                   forced=sum(r["later"]["forced_failure"] for r in valid))
    metrics["continuous_1s"] = count_pairs(("0" not in r["now"]["hold"][:window], "0" not in r["executed"])
                                           for r in valid)
    metrics["at_1s"] = count_pairs((r["now"]["hold"][window-1]=="1", r["executed"][-1]=="1") for r in valid)
    for field in ("end", "all_hold", "common_end"):
        metrics[field] = count_pairs((r["now"][field], r["later"][field]) for r in valid)
    return metrics


def first_opportunity(metrics, field):
    """Compute success ceilings conditional on reaching the privileged checkpoint."""
    task_counts = [v[field] for k,v in metrics.items() if k != "pooled"]
    total = metrics["pooled"][field]
    def fixed(c):
        return c["both"] + max(c["now_only"], c["later_only"])
    oracle = total["both"] + total["now_only"] + total["later_only"]
    per_task = sum(map(fixed, task_counts))
    return dict(hold_now=total["both"]+total["now_only"], continue_then_hold=total["both"]+total["later_only"],
                best_single=fixed(total), best_by_task=per_task, oracle=oracle, extra_within_task=oracle-per_task)


def report(root=ROOT):
    data = {f: read_jsonl(root / "guard" / (f + ".jsonl")) for f in SOURCES}
    contrasts = rule_contrasts(data)
    print("Rule options", contrasts["guard_or_timer"]["pooled"], contrasts["leave_one_scene_out"])
    path = root / "first_pairs"
    for line in (path / "driver.sha256").read_text().splitlines():
        digest, filename = line.split()
        check(sha256((Path(__file__).parent / Path(filename).name).read_bytes()).hexdigest() == digest, filename)
    groups = {}
    for f, src in data.items():
        group = sorted(sum((read_jsonl(path / f"{f}-{i}.jsonl") for i in (0,1)), []), key=lambda r: r["tag"])
        check(len(group)==16, f)
        for r, original in zip(group, src, strict=True):
            verify_pair(r, original)
        groups[f] = group
    metrics = {k: first_stats(v) for k,v in {**groups, "pooled":sum(groups.values(), [])}.items()}
    for key, counts in metrics.items():
        print(key, counts["valid"], counts["continuous_1s"], counts["end"])
    print(metrics["pooled"])
    bounds = {k:first_opportunity(metrics,k) for k in ("continuous_1s","at_1s","end","common_end","all_hold")}
    write_json(root / "opportunity.json", dict(rules=contrasts, first=metrics, first_bounds=bounds))


if __name__ == "__main__":
    report()
