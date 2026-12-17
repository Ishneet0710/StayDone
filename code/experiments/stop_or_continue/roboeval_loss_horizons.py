"""Join two existing train-only replays. Run from stop_or_continue with Python 3.10+."""

import csv
from collections import Counter
from hashlib import sha256

from roboeval_opportunity import (ROOT, SOURCES, STEPS_PER_SECOND, check, count_pairs, outcome,
                                  read_jsonl, verify_pair)


def verify_files(folder):
    expected = {}
    for sums in folder.glob("[0-9]*.sha256"):
        for line in sums.read_text().splitlines():
            digest, name = line.split()
            if name.endswith(".jsonl"):
                check(name not in expected, name)
                expected[name] = digest
    check(set(expected) == {p.name for p in folder.glob("*.jsonl")}, folder)
    for name, digest in expected.items():
        check(sha256((folder / name).read_bytes()).hexdigest() == digest, name)


def rows(root):
    guard, pairs = root / "guard", root / "first_pairs"
    for folder in (guard, pairs):
        verify_files(folder)
    for task in SOURCES:
        original = read_jsonl(guard / f"{task}.jsonl")
        forks = [r for part in range(2) for r in read_jsonl(pairs / f"{task}-{part}.jsonl")]
        forks.sort(key=lambda r: r["tag"])
        check(len(original) == len(forks) == 16, task)
        # Same leave-one-out comparison as roboeval_opportunity.rule_contrasts.
        gains = [int(outcome(s, "guarded")["end"]) - int(outcome(s, "timer")["end"]) for s in original]
        for i, (s, r) in enumerate(zip(original, forks, strict=True)):
            check(s["tag"] == f"{task}_{8000000+i}_r0", s["tag"])
            verify_pair(r, s)
            rule = "guarded" if sum(gains) - gains[i] > 0 else "timer"
            for key in s["stops"]:
                branch = outcome(s, key)
                check(branch["prefix_exact"] and branch["initial_fingerprint"] == s["initial"]
                      and branch["planned_stop"] == s["stops"][key]
                      and branch["end"] == (not branch["forced_failure"] and branch["hold"][-1] == "1"),
                      s["tag"])
            row = dict(tag=s["tag"], task=task, first_step=r["at"], reason=r["reason"],
                       deadline_end=outcome(s, "deadline")["end"], loo_rule=rule,
                       other_successes=" ".join(k for k in s["stops"] if k != rule and outcome(s, k)["end"]),
                       loo_end=outcome(s, rule)["end"], forced_deadline=outcome(s, "deadline")["forced_failure"],
                       lost_within_1s=None, first_end=None, first_at_6s=None, extra_at_6s=None)
            if r["reason"] is None:
                check(len(r["executed"]) == STEPS_PER_SECOND, s["tag"])
                row.update(lost_within_1s="0" in r["executed"], first_end=r["now"]["end"],
                           first_at_6s=r["now"]["common_end"], extra_at_6s=r["later"]["common_end"])
            else:
                check(r["reason"] == "unreached", r["tag"])
            yield row


def summarize(data):
    matched = [r for r in data if r["reason"] is None]
    short = [r for r in matched if r["lost_within_1s"]]
    wins = [r for r in matched if r["first_end"] and not r["deadline_end"]]
    misses = [r for r in data if not r["loo_end"]]
    def alternative(r):
        if r["reason"] == "unreached":
            return "never_reached"
        if r["first_end"]:
            return "first"
        if r["deadline_end"]:
            return "deadline"
        if r["extra_at_6s"]:
            return "extra_second"
        return "none_of_three"

    return dict(starts=len(data), reached=len(matched), interrupted=len(short),
                loo_misses=Counter(map(alternative, misses)),
                other_rules_on_remaining=[(r["tag"], r["other_successes"]) for r in misses
                                          if alternative(r) == "none_of_three" and r["other_successes"]],
                interrupted_at_6s=count_pairs((r["first_at_6s"], r["extra_at_6s"]) for r in short),
                first_vs_deadline=count_pairs((r["first_end"], r["deadline_end"]) for r in matched),
                first_only_continuous_under_1s_of_action=sum(not r["lost_within_1s"] for r in wins),
                first_only_also_won_by_loo=sum(r["loo_end"] for r in wins),
                loo_vs_deadline=count_pairs((r["loo_end"], r["deadline_end"]) for r in data))


if __name__ == "__main__":
    data = list(rows(ROOT))
    for label, subset in [("all", data), ("without forced deadline failures",
                                         [r for r in data if not r["forced_deadline"]])]:
        print(label, summarize(subset))
    print("By task, first-only wins and next-second interruptions",
          Counter((r["task"], r["lost_within_1s"]) for r in data if r["first_end"] and not r["deadline_end"]))
    with (ROOT / "loss_horizons.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
