from copy import deepcopy
from unittest import TestCase

from roboeval_opportunity import count_pairs, first_opportunity, first_stats, opportunity, verify_pair


class TestOpportunity(TestCase):
    def test_reversal_count(self):
        pairs = [(1, 1), (0, 0), (1, 0), (1, 0), (0, 1)]
        self.assertEqual(count_pairs(pairs), dict(both=1, now_only=2, later_only=1, neither=1))
        rows = [dict(stops={"now":1, "later":2}, holds={"1":dict(end=a), "2":dict(end=b)}) for a,b in pairs]
        self.assertEqual(opportunity(rows, ["now","later"]), dict(best_fixed=3, oracle=4, gap=1))

    def test_opposite_choices_across_tasks_need_no_within_task_selector(self):
        first, second = [(1, 0), (1, 1)], [(0, 1), (0, 0)]
        metrics = {k: dict(end=count_pairs(v)) for k,v in
                   (("a", first), ("b", second), ("pooled", first+second))}
        bound = first_opportunity(metrics, "end")
        self.assertEqual((bound["best_single"], bound["best_by_task"], bound["oracle"]), (2,3,3))
        self.assertEqual(bound["extra_within_task"], 0)

    @staticmethod
    def pair():
        src = dict(tag="demo", initial="a", termination="budget", predicates="01"+"0"+"1"*19,
                   stops={"deadline":22}, holds={})
        branch = dict(planned_stop=2, steps=2, end=True, common_end=True, all_hold=True,
                      prefix_exact=True, forced_failure=False, pred_at_stop=True, hold="1"*100,
                      initial_fingerprint="a", checkpoint_fingerprint="b")
        row = dict(tag="demo", initial="a", termination="budget", at=2, reason=None, now=branch,
                   later=dict(branch, planned_stop=22, steps=22), executed="0"+"1"*19)
        return row, src

    def test_transient_loss_is_distinct_from_final_outcome(self):
        row, src = self.pair()
        verify_pair(row, src)
        stats = first_stats([row])
        self.assertEqual(stats["continuous_1s"]["now_only"], 1)
        for key in ("at_1s", "end", "common_end"):
            self.assertEqual(stats[key]["both"], 1)

    def test_forced_failure_remains_in_denominator(self):
        row, src = self.pair()
        src.update(termination="fail", predicates=src["predicates"][:12])
        row.update(termination="fail", executed="0"+"1"*8+"0"*11)
        row["later"].update(steps=12, forced_failure=True, hold=None, end=False, all_hold=False, common_end=False)
        verify_pair(row, src)
        stats = first_stats([row])
        self.assertEqual(stats["valid"], 1)
        self.assertEqual(stats["end"]["now_only"], 1)

    def test_detect_mismatching_fork_or_trace(self):
        row, src = self.pair()
        for key, val in (("prefix_exact",False), ("checkpoint_fingerprint","wrong"), ("hold","0"*100)):
            changed = deepcopy(row)
            changed["later"][key] = val
            with self.assertRaises(ValueError):
                verify_pair(changed, src)
        row["executed"] = "1"*20
        with self.assertRaises(ValueError):
            verify_pair(row, src)
