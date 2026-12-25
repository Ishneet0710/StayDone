"""CALVIN pilot inputs and queue choices. No policy or simulator imports."""
import csv
import json
from pathlib import Path

if __package__:
    from .build_cases import DESTINATIONS, validate
else:
    from build_cases import DESTINATIONS, validate

# Frozen development starts in the order specified by the root README.
STARTS = (
    (1701, "T01", "red_block"),
    (1702, "T06", "blue_block"),
    (1703, "T11", "pink_block"),
    (1704, "T17", "blue_block"),
    (1705, "T21", "red_block"),
    (1706, "T29", "pink_block"),
    (1707, "T39", "red_block"),
    (1708, "T47", "pink_block"),
)
LIFT_BUDGET = 160
TRANSFER_BUDGET = 160  # Includes any actions left from the lift.
SETTLE_STEPS = 15
CHUNK_SIZE = 20


def manifest(path=Path(__file__).with_name("development_cases.csv")):
    """Return one common lift per start. The third skill is outside this pilot."""
    with path.open(newline="", encoding="utf-8") as source:
        catalog = validate(csv.DictReader(source))

    starts = []
    for seed, template, target in STARTS:
        start = catalog.get((template, target))
        if not start:
            raise ValueError(f"missing pilot start {template}/{target}")
        if (start["drawer"] != "open" or start["grasped"] != "0"
                or start[target] != "table" or start["lift"] != f"lift_{target}_table"):
            raise ValueError(f"invalid lift for {template}/{target}")
        starts.append(dict(reset_seed=seed, **start, destinations=DESTINATIONS))
    return starts


def prefixes(remaining):
    """Map each unique action count to the rules that share that execution."""
    if type(remaining) is not int or not 0 <= remaining < CHUNK_SIZE:
        raise ValueError("remaining must count unissued actions after a lift control")
    counts = {"clear": 0, "half": (remaining + 1) // 2, "finish": remaining}
    grouped = {}
    for rule, count in counts.items():
        grouped.setdefault(count, []).append(rule)
    return grouped


if __name__ == "__main__":
    for start in manifest():
        print(json.dumps(start))
