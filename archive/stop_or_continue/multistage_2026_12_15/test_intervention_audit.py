import json
import unittest
from intervention_audit import HERE, index, report


class InterventionAudit(unittest.TestCase):
    def test_duplicate_or_unmatched_tags(self):
        with self.assertRaises(ValueError):
            index([{"tag": "x"}, {"tag": "x"}])
        with self.assertRaises(ValueError):
            index([{"tag": "x"}], {"y": {}})

    def test_pair_reproduction(self):
        data = report()
        reference = json.loads((HERE / "results/override.json").read_text())["groups"]
        for task, group in dict(data["by_task"], all=data["all_trials"]).items():
            ref = reference[task]
            self.assertEqual(group["n"], ref["n"])
            self.assertEqual(group["oracle"], ref["ceiling"])
            for k, v in ref["table"].items():
                self.assertEqual(group["at_event"][k], dict(success=v["success"],
                                 gained=v["wins"], lost=v["losses"], late=v["waits"],
                                 mean_steps=v["mean_steps"]))

    def test_timing_and_accounting(self):
        all_trials = report()["all_trials"]
        rules = all_trials["at_event"]
        self.assertEqual(all_trials["n"], 64)
        for k, result in rules.items():
            self.assertEqual(result["success"], rules["stop"]["success"] + result["gained"] - result["lost"])
            self.assertLessEqual(result["success"], all_trials["oracle"])
            if k.startswith(("rgb_", "dino_")):
                self.assertTrue(k.endswith("_0"))
        for k, overlap in all_trials["delayed_overlap_only"].items():
            self.assertNotIn(k, rules)
            self.assertEqual(overlap.keys(), all_trials["outcomes"].keys())
            for pair, count in overlap.items():
                self.assertLessEqual(count, all_trials["outcomes"][pair])
