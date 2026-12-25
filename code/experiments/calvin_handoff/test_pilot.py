"""Offline checks of the CALVIN plan. Uses only the Python standard library."""
import csv
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .pilot import CHUNK_SIZE, DESTINATIONS, manifest, prefixes
else:
    from pilot import CHUNK_SIZE, DESTINATIONS, manifest, prefixes


class PilotPlan(unittest.TestCase):
    def test_one_grasp_two_destinations(self):
        starts = manifest()
        self.assertEqual([x["reset_seed"] for x in starts], list(range(1701, 1709)))
        self.assertEqual(len({x["template"] for x in starts}), 8)
        self.assertEqual(DESTINATIONS, ("stack_block", "place_in_drawer"))
        for start in starts:
            self.assertEqual(start["destinations"], DESTINATIONS)
            self.assertNotIn("follow_up", start)
            self.assertNotIn("destination", start)
            self.assertEqual(start[start["target"]], "table")

    def test_require_matched_starts_and_both_destinations(self):
        with Path(__file__).with_name("development_cases.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.csv"
            stack = next(row for row in rows if row["template"] == "T01"
                         and row["target"] == "red_block" and row["destination"] == "stack_block")
            missing = [row for row in rows if row != stack]
            for broken in (missing, [dict(stack, slider="other"), *missing], [stack, *rows]):
                with path.open("w", newline="") as target:
                    writer = csv.DictWriter(target, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(broken)
                with self.assertRaises(ValueError):
                    manifest(path)

    def test_duplicate_and_odd_prefixes(self):
        self.assertEqual(prefixes(0), {0: ["clear", "half", "finish"]})
        self.assertEqual(prefixes(1), {0: ["clear"], 1: ["half", "finish"]})
        self.assertEqual(prefixes(5), {0: ["clear"], 3: ["half"], 5: ["finish"]})
        self.assertEqual(list(prefixes(19)), [0, 10, 19])
        for invalid in (-1, CHUNK_SIZE, 1.5, True):
            with self.assertRaises(ValueError):
                prefixes(invalid)


if __name__ == "__main__":
    unittest.main()
