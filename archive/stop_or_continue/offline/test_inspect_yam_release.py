from unittest import TestCase

from inspect_yam_release import first_open, right_reopen


class TestYamRelease(TestCase):
    def test_initial_open_and_partial_close(self):
        cmds = [(1, 1)] * 8 + [(0, 1)] * 3 + [(1, 0)] * 2 + [(1, 1)]
        self.assertIsNone(first_open(cmds))
        self.assertIsNone(right_reopen(cmds, None))

    def test_close_need_not_be_simultaneous(self):
        cmds = [(0.2, 1)] * 3 + [(1, 0.2)] * 3 + [(1, 0.79), (1, 0.8)]
        self.assertEqual(first_open(cmds), 7)
        self.assertIsNone(right_reopen(cmds, 7))

    def test_only_new_right_streak_counts(self):
        cmds = [(0, 0)]*3 + [(1, 1)] + [(0, 1)]*3 + [(1, 0)]*2 + [(1, 1)]
        self.assertIsNone(right_reopen(cmds, 3))
        cmds += [(1, 0)]*3 + [(1, 0.5), (1, 1)]
        self.assertEqual(first_open(cmds), 3)
        self.assertEqual(right_reopen(cmds, 3), len(cmds)-1)
