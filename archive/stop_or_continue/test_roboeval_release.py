from unittest import TestCase

from roboeval_release import events, protocol, select
from roboeval_release_report import recompute


class TestRelease(TestCase):
    def setUp(self):
        self.cfg = protocol()

    def test_close_streaks_are_symmetric_and_use_current_command(self):
        for left, right in ((0, 1), (1, 0)):
            commands = [[left, right]] * 20 + [[1, 1]] * 4 + [[right, left]]
            event, = events(commands, self.cfg)
            self.assertTrue(event["accept"])
            self.assertEqual(event["prior"] - event["other_prior"], 20)
            self.assertFalse(event["both_open"])
            self.assertEqual(select(commands, self.cfg, 400)[1]["history"], 30)

    def test_skip_first_open_then_both_open(self):
        commands = [[1, 0]] * 19 + [[1, 1]] * 5 + [[0, 1]] * 4 + [[0, 0]]
        t, s = select(commands, self.cfg, 400)
        self.assertEqual((t["first"], t["history"], t["both"]), (25, 29, 29))
        self.assertEqual((s["history"], s["immediate"]), (34, 29))
        self.assertEqual(s["floor"], 400)
        self.assertEqual(select(commands + [[1, 1]] * 60 + [[0, 0]], self.cfg, 400)[0]["history"], 29)

    def test_missing_release_short_grasp_and_budget_fallback(self):
        self.assertEqual(select([[1, 0]] * 2 + [[0, 0]], self.cfg, 200)[1]["history"], 200)
        commands = [[0, 1]] * 398 + [[0, 0]] * 3
        t, s = select(commands, self.cfg, 400)
        self.assertEqual(t["history"], 399)
        self.assertEqual(s["history"], 400)
        self.assertIsNone(select(commands, self.cfg, 200)[0]["history"])

    def test_independent_reconstruction_catches_tampering(self):
        commands = [[1, 0]] * 25 + [[1, 1]] * 5 + [[0, 1]] * 42
        triggers, stops = select(commands, self.cfg, 400)
        stops["historical"] = 400
        row = dict(changes=[[1, [1, 0]], [26, [1, 1]], [31, [0, 1]]], count=72, judge=None,
                   stops=stops, triggers=triggers, family="PackBox", tag="synthetic")
        self.assertEqual(recompute(row, self.cfg, 400), stops)
        row["triggers"]["history"] += 1
        with self.assertRaises(ValueError):
            recompute(row, self.cfg, 400)

    def test_initial_close_is_not_an_observed_grasp_transition(self):
        from roboeval_release_check import choices
        for initial in ([1, 0], [0, 1]):
            commands = [initial] * 30 + [[0, 0]] * 8 + [initial] * 28 + [[0, 0]]
            t, s = choices(commands, 400, self.cfg)
            self.assertEqual((t["original"], t["transition"], t["combined"]), (31, 67, 67))
            self.assertEqual(s["combined"], 72)
            t, s = choices(commands[:38], 400, self.cfg)
            self.assertIsNone(t["combined"])
            self.assertEqual(s["combined"], 400)

    def test_diagnostic_requires_both_conditions(self):
        from roboeval_release_check import choices
        commands = [[0, 0]] * 12 + [[0, 1]] * 7 + [[1, 1]] * 8 + [[0, 1]] * 23 + [[0, 0]]
        t, s = choices(commands, 400, self.cfg)
        self.assertEqual((t["transition"], t["combined"]), (28, 51))
        self.assertEqual(s["combined"], 56)

    def test_diagnostics_count_both_directions_and_keep_missed_goals_separate(self):
        from roboeval_release_report import diagnostics
        rows = []
        for hist, deadline, first in ((1, 0, 8), (0, 1, 18), (0, 0, None), (1, 1, 5)):
            outcomes = dict(deadline=deadline, history=hist, immediate=0, timer=deadline, per_task=hist)
            rows.append(dict(first_success=first, stops=dict(history=10), triggers=dict(history=5),
                             results={k: dict(end=bool(v)) for k, v in outcomes.items()}))
        d = diagnostics(rows)
        self.assertEqual(d["reached"], 3)
        self.assertEqual(d["reached_but_lost_at_deadline_hold"], 1)
        self.assertEqual(d["early_successes_in_lost_scenes"]["history"], 1)
        self.assertEqual(d["history_stop_before_first"], 1)
        self.assertEqual(d["accepted_at_first"], 1)
        self.assertEqual(d["history_vs_deadline"], dict(both=1, left_only=1, right_only=1, neither=1))

    def test_guard_skips_initial_close_then_detects_observed_regrasp(self):
        from roboeval_guard import plan
        commands = [[0, 1]] * 8 + [[0, 0]] * 12 + [[1, 0]] * 10 + [[0, 0]] * 2
        result = plan(commands, 32, 25)
        self.assertEqual(result["initial_guard"], 32)
        self.assertEqual(result["immediate"], 9)
        self.assertEqual(result["guarded"], 31)
        self.assertEqual(result["plus_five"], 32)

    def test_reset_objects_match_collection(self):
        from types import SimpleNamespace
        from roboeval_timing import object_positions
        def obj(x):
            return SimpleNamespace(body=SimpleNamespace(get_position=lambda: [x, x+1, x+2]))
        env = SimpleNamespace(books=[obj(1), obj(11)], kitchenpot=obj(5))
        self.assertEqual(object_positions(env, "PickSingleBookFromTable"), [1, 2, 3])
        self.assertEqual(object_positions(env, "LiftPot"), [5, 6, 7])
        self.assertEqual(object_positions(env, "StackSingleBookShelf"), [])
        self.assertEqual(object_positions(env, "RotateValve"), [])
