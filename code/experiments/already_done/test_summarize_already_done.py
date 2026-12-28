import unittest

import numpy as np

from summarize_already_done import by_task, measure


class Tests(unittest.TestCase):
    def test_left_alone(self):
        self.assertFalse(any(measure(np.ones(3, bool), np.zeros((4, 3)), np.zeros((4, 2, 3))).values()))

    def test_undone_then_redone(self):
        arm = np.zeros((4, 3))
        arm[2, 0] = 0.2
        m = measure(np.array([True, False, True]), arm, np.zeros((4, 2, 3)))
        self.assertTrue(m["arm_moved"] and m["ever_undone"])
        self.assertFalse(m["undone_at_end"] or m["object_moved"])

    def test_one_object_moved(self):
        things = np.zeros((4, 2, 3))
        things[3, 1, 2] = 0.03
        self.assertTrue(measure(np.ones(3, bool), np.zeros((4, 3)), things)["object_moved"])

    def test_tasks_count_equally(self):
        rows = [dict(task="a", x=True)] * 9 + [dict(task="b", x=False)]
        self.assertAlmostEqual(by_task(rows, "x", np.random.default_rng(0))[0], 0.5)


if __name__ == "__main__":
    unittest.main()
