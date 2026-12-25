"""Retrospective routing at the stop. Later camera frames can only describe alarms."""
import argparse
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTCOMES = {(False, True): "helped", (True, False): "harmed",
            (True, True): "both_good", (False, False): "both_bad"}


def index(records, expected=None):
    keyed = {r["tag"]: r for r in records}
    if len(keyed) != len(records) or (expected is not None and keyed.keys() != expected.keys()):
        raise ValueError("Duplicated or unmatched episode IDs")
    return keyed


def join(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    pairs = index(read("results/override")["decisions"])
    baseline = index(read("results/compare")["decisions"], pairs)
    cross = index(read("evidence/cross")["decisions"], pairs)
    verify = read("evidence/verification")["results"]
    judges = {mode + "_" + cut: index(block["records"], pairs)
              for mode, by_cut in verify.items() for cut, block in by_cut.items()}
    rows = []
    for tag, pair in sorted(pairs.items()):
        obs = baseline[tag]["obs"]
        cap = obs["cap_4"]
        early, late = pair["end"]
        c = cross[tag]
        if (c["task"] != pair["task"] or baseline[tag]["task"] != pair["task"]
                or c["held"] != early or cap["ok"] != early or cap["steps"] != pair["steps"][0]
                or pair["steps"][0] > pair["steps"][1]):
            raise ValueError("Inconsistent stop " + tag)
        # A rejection at t=0 selects the unpaused, longer action sequence.
        routing = dict(pair["options"])
        routing.update({k: not v for k, v in c["decisions"].items() if k.endswith("_0")})
        alarms = {k: not c["decisions"][k] for k in ("motion_all", "dino_local_10", "joint_all_10")}
        for name, judge in judges.items():
            v = judge[tag]
            if v["held"] != early or v["at_stop"] != c["at_stop"]:
                raise ValueError("Mismatched verification trial " + tag)
            for k in ("rbm_0", "latest_0"):
                routing[name + "_" + k] = not v["approve"][k]
            for k in ("motion_fit_5", "combined_10"):
                alarms[name + "_" + k] = not v["approve"][k]
        old = obs["first_guard_or_task_timer"]
        rows.append(dict(tag=tag, task=pair["task"], end=[early, late], steps=pair["steps"],
                         outcome=OUTCOMES[early, late], at_stop=c["at_stop"], route_late=routing,
                         delayed_alarms=alarms, historical=[old["ok"], old["steps"]]))
    return rows


def counts(rows):
    totals = Counter(r["outcome"] for r in rows)
    return {k: totals[k] for k in OUTCOMES.values()}


def summarize(rows):
    def measure(stops):
        results = [ok for ok, steps in stops]
        return dict(success=sum(results), mean_steps=sum(n for ok, n in stops) / len(stops),
                    gained=sum(ok and not r["end"][0] for ok, r in zip(results, rows)),
                    lost=sum(not ok and r["end"][0] for ok, r in zip(results, rows)))
    rules = {}
    for key in rows[0]["route_late"]:
        picks = [r["route_late"][key] for r in rows]
        rules[key] = dict(late=sum(picks), **measure([(r["end"][p], r["steps"][p])
                                                   for r, p in zip(rows, picks)]))
    # These frames require holding. Their corresponding resume branches do not exist.
    alarms = {k: counts(r for r in rows if r["delayed_alarms"][k])
              for k in rows[0]["delayed_alarms"]}
    return dict(n=len(rows), outcomes=counts(rows), oracle=sum(any(r["end"]) for r in rows),
                historical_guard_or_timer=measure([r["historical"] for r in rows]),
                at_event=rules, delayed_overlap_only=alarms)


def report(root=HERE):
    rows = join(root)
    tasks = sorted({r["task"] for r in rows})
    return dict(all_trials=summarize(rows),
                by_task={t: summarize([r for r in rows if r["task"] == t]) for t in tasks},
                trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "evidence/intervention.json")
    args = parser.parse_args()
    data = report()
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(data["all_trials"]["outcomes"])
