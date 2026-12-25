"""Build candidate CALVIN instructions, not simulator trajectories or official test scores."""
import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import itertools
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
REVISION = "fa03f01f19c65920e18cf37398a9ce859274af76"
BLOB = "cf66915283ab5b4dbbc5ea5eefcb954cfd87e7e2"
SOURCE = (f"https://raw.githubusercontent.com/mees/calvin/{REVISION}/"
          "calvin_models/calvin_agent/evaluation/multistep_sequences.py")
OBJECTS = ("red_block", "blue_block", "pink_block")
DESTINATIONS = ("stack_block", "place_in_drawer")


def definitions(path=None):
    if path is None:
        with urlopen(SOURCE, timeout=20) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    digest = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    if digest != BLOB:
        raise ValueError("Unexpected revision of CALVIN symbolic definitions")
    # Read only literal constants. Do not import or run the downloaded file.
    data = {}
    for node in ast.walk(ast.parse(raw)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
            if name in ("tasks", "task_categories", "possible_conditions"):
                data[name] = ast.literal_eval(node.value)
    return data


def advance(state, action, rules):
    valid = [rule for rule in rules[action] if all(
        state[key] in (value if isinstance(value, list) else [value])
        for key, value in rule["condition"].items())]
    if len(valid) != 1:
        raise ValueError((action, state, len(valid)))
    return {**state, **valid[0]["effect"]}


def cases(data):
    """Use the official state vocabulary and a two-table-block development subset."""
    mapping = data["possible_conditions"]
    rules = data["tasks"]
    categories = data["task_categories"]
    idx = 0
    for values in itertools.product(*mapping.values()):
        state = dict(zip(mapping, values))
        on_table = [k for k in OBJECTS if state[k] == "table"]
        if len(on_table) != 2 or state["drawer"] != "open" or state["grasped"]:
            continue
        idx += 1
        for target in on_table:
            skill = "lift_" + target + "_table"
            led = "turn_off_led" if state["led"] else "turn_on_led"
            stack, drawer = DESTINATIONS
            for path in ((skill, stack), (skill, drawer, "close_drawer"), (skill, drawer, led)):
                if len({categories[t] for t in path}) != len(path):
                    raise ValueError("Repeated CALVIN skill category")
                end = state
                for action in path:
                    end = advance(end, action, rules)
                expected = "stacked_top" if path[1] == stack else "drawer"
                if end[target] != expected or end["grasped"]:
                    raise ValueError("Target did not reach its symbolic destination")
                yield dict(template=f"T{idx:02}", **state, target=target, lift=skill,
                           destination=path[1], follow_up=path[2] if len(path) == 3 else "")


def validate(rows):
    """Validate the catalog and return one common start per (template, lift target)."""
    starts = {}
    paths = defaultdict(list)
    for row in rows:
        key = row["template"], row["target"]
        start = {k: v for k, v in row.items() if k not in ("destination", "follow_up")}
        if starts.setdefault(key, start) != start:
            raise ValueError(f"Mismatched reset or lift for {key}")
        paths[key].append((row["destination"], row["follow_up"]))

    templates = {template for template, _ in starts}
    if len(templates) != 48 or len(starts) != 96:
        raise ValueError("Unbalanced symbolic design")

    stack, drawer = DESTINATIONS
    for key, actions in paths.items():
        toggle = "turn_off_led" if int(starts[key]["led"]) else "turn_on_led"
        expected = {(stack, ""), (drawer, "close_drawer"), (drawer, toggle)}
        if len(actions) != len(expected) or set(actions) != expected:
            raise ValueError(f"Missing or duplicate instruction path for {key}")
    return starts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Pinned CALVIN multistep_sequences.py, for offline use")
    parser.add_argument("--output", type=Path, default=HERE / "development_cases.csv")
    args = parser.parse_args()
    rows = list(cases(definitions(args.source)))
    validate(rows)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"48 symbolic templates, 96 lift choices, {len(rows)} instruction paths. No robot runs.")
