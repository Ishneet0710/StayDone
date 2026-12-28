import unittest

import numpy as np

from summarize_causes import longest, measure

PARTS = dict(names=["basket_1", "ketchup_1", "soup_1"], movable=["basket_1", "ketchup_1", "soup_1"],
             in_goal=["basket_1", "soup_1"], to_move=["soup_1"])


def scene(steps=101):
    return np.ones(steps, bool), np.zeros((steps, 3)), np.zeros((steps, 3, 3))


class Causes(unittest.TestCase):
    def test_longest(self):
        self.assertEqual(longest([1, 1, 0, 1, 1, 1, 0]), 3)

    def test_left_alone(self):
        r = measure(*scene(), **PARTS)
        self.assertTrue(r["left_alone"] and r["ends_still"])
        self.assertFalse(r["wrong_object"] or r["undone"] or r["arm_moved"])

    def test_wrong_object_is_hidden_from_the_goal(self):
        goal, arm, things = scene()
        things[50:, 1, 2] = 0.1
        r = measure(goal, arm, things, **PARTS)
        self.assertTrue(r["wrong_object"] and r["hidden"])
        self.assertFalse(r["left_alone"] or r["redone"])
        self.assertFalse(measure(goal, arm, things, **PARTS, gone={"ketchup_1"})["wrong_object"])

    def test_flicker_is_not_undone(self):
        goal, arm, things = scene()
        goal[10:15] = False
        self.assertFalse(measure(goal, arm, things, **PARTS)["undone"])
        goal[10:25] = False
        self.assertTrue(measure(goal, arm, things, **PARTS)["undone"])

    def test_unfinished_scene_has_no_undone(self):
        goal, arm, things = scene()
        goal[:] = False
        self.assertNotIn("undone", measure(goal, arm, things, **PARTS))


if __name__ == "__main__":
    unittest.main()
