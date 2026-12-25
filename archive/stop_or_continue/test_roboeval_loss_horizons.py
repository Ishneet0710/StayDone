"""Regression checks for the joined 14 December training archive."""
from unittest import TestCase

from roboeval_loss_horizons import ROOT, rows, summarize


class TestLossHorizons(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = list(rows(ROOT))

    def test_short_and_long_windows(self):
        result = summarize(self.data)
        self.assertEqual((result["starts"], result["reached"], result["interrupted"]), (128, 125, 26))
        self.assertEqual(result["interrupted_at_6s"], dict(both=10, now_only=6, later_only=3, neither=7))
        self.assertEqual(result["first_vs_deadline"], dict(both=82, now_only=31, later_only=6, neither=6))
        self.assertEqual(result["first_only_continuous_under_1s_of_action"], 22)

    def test_rule_disagreements(self):
        result = summarize(self.data)
        self.assertEqual(result["loo_vs_deadline"], dict(both=87, now_only=28, later_only=1, neither=12))
        self.assertEqual(result["first_only_also_won_by_loo"], 28)
        self.assertEqual(result["loo_misses"], dict(first=3, deadline=1, never_reached=3, none_of_three=6))
        self.assertEqual(result["other_rules_on_remaining"], [("StackTwoBlocks_8000002_r0", "plus_one")])

    def test_forced_failures_sensitivity(self):
        result = summarize([r for r in self.data if not r["forced_deadline"]])
        self.assertEqual(result["starts"], 124)
        self.assertEqual(result["first_vs_deadline"]["now_only"], 28)
        self.assertEqual(result["first_only_continuous_under_1s_of_action"], 20)
