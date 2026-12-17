import unittest

import numpy as np

from roboeval_continuation import continuation_stop


class TestContinuation(unittest.TestCase):
    def setUp(self):
        self.row = dict(t=4, K=2, deadline=14)
        self.actions = np.arange(14).reshape(-1, 1)
        self.plan = dict(t=np.array([4, 6, 9]), K=np.array([2, 3, 2]),
                         pending_actions=np.array([[[4], [5], [0]], [[6], [7], [8]], [[9], [10], [0]]]))

    def test_three_actual_intervals_and_budget_cap(self):
        self.assertEqual(continuation_stop(self.row, self.plan, self.actions, "budget", chunks=2), 9)
        self.assertEqual(continuation_stop(self.row, self.plan, self.actions, "budget"), 11)
        self.row.update(deadline=10)
        self.assertEqual(continuation_stop(self.row, self.plan, self.actions, "budget"), 10)
        self.row.update(K=0, t=10)
        self.assertEqual(continuation_stop(self.row, {}, self.actions, "budget"), 10)

    def test_truncation_requires_forced_failure(self):
        with self.assertRaises(ValueError):
            continuation_stop(self.row, self.plan, self.actions[:7], "budget")
        self.assertEqual(continuation_stop(self.row, self.plan, self.actions[:7], "fail"), 7)

    def test_detect_different_future_controls(self):
        self.actions[9] = 0
        with self.assertRaises(AssertionError):
            continuation_stop(self.row, self.plan, self.actions, "budget")
