import unittest
from contextlib import redirect_stdout
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from roboeval_confirmed_trigger import confirm_scores
from roboeval_timing import (
    Start,
    causal_clip,
    choose_trigger,
    legacy_initial_fingerprint,
    make_pair,
    replay_branch,
    report,
    select_threshold,
    write_json,
    write_jsonl,
)


class Fixture:
    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.runs = []

    def reset(self, seed):
        self.n = 0
        self.success = False
        self.fail = False
        np.random.seed(seed)
        self.runs.append([])
        return {"proprioception": np.array([0.0])}, {}

    def step(self, action):
        self.n += 1
        self.success = self.n >= 10
        self.fail = self.n == self.fail_at
        self.runs[-1].append(action.copy())
        return {"proprioception": np.array([self.n])}, 0.0, self.success or self.fail, False, {}


def sample(termination="budget"):
    env = Fixture()
    initial, _ = env.reset(seed=17)
    fingerprint = legacy_initial_fingerprint(initial, env, "LiftTray")
    return Start("LiftTray", "development", 17, "LiftTray_17_r0", ".", 40, "Lift the tray", termination, fingerprint)


class TestTiming(unittest.TestCase):
    def setUp(self):
        self.actions = np.arange(40 * 14, dtype=np.float32).reshape(40, 14)
        self.trace = np.arange(1, 41) >= 10
        self.steps = np.array([10, 20, 30, 40])
        self.scores = np.array([0.2, 0.9, 0.95, 1.0])

    def pair(self, env, start=None, actions=None, reference=None, threshold=0.8):
        return make_pair(env, start or sample(), self.actions if actions is None else actions,
                         self.trace if reference is None else reference, self.steps, self.scores,
                         np.ones(len(self.steps)), threshold)

    def test_hold_starts_after_twenty_and_thirty_actions(self):
        env = Fixture()
        row = self.pair(env)
        self.assertFalse(row["excluded"])
        self.assertFalse(row["pending_plan_available"])
        self.assertFalse(row["action_model_available"])
        self.assertEqual((row["t"], row["K"]), (20, 10))
        self.assertEqual(len(row["now"]["hold"]), 100)
        self.assertEqual(len(row["wait"]["hold"]), 100)
        np.testing.assert_array_equal(env.runs[0][:20], self.actions[:20])
        np.testing.assert_array_equal(env.runs[1][:30], self.actions[:30])
        np.testing.assert_array_equal(env.runs[0][20][12:14], self.actions[19, 12:14])
        np.testing.assert_array_equal(env.runs[1][30][12:14], self.actions[29, 12:14])
        self.assertEqual((len(env.runs[0]), len(env.runs[1])), (130, 130))

    def test_future_does_not_change_trigger_or_clip(self):
        images = np.arange(4 * 3 * 2 * 2, dtype=np.uint8).reshape(4, 3, 2, 2)
        mutated = images.copy()
        mutated[2:] = 255
        np.testing.assert_array_equal(causal_clip(images, self.steps, 20), causal_clip(mutated, self.steps, 20))
        alternate = self.scores.copy()
        alternate[2:] = 0
        self.assertEqual(choose_trigger(self.steps, self.scores, 0.8, 40),
                         choose_trigger(self.steps, alternate, 0.8, 40))

    def test_missed_or_too_late_trigger_uses_one_shared_deadline_branch(self):
        env = Fixture()
        row = self.pair(env, threshold=0.975)
        self.assertEqual((row["trigger"], row["t"], row["K"]), ("deadline_fallback", 40, 0))
        self.assertEqual(len(env.runs), 1)
        self.assertEqual(row["now"], row["wait"])

    def test_forced_failure_does_not_remove_earlier_trigger(self):
        env = Fixture(fail_at=25)
        row = self.pair(env, sample("fail"), self.actions[:25], self.trace[:25])
        self.assertEqual(row["t"], 20)
        self.assertFalse(row["excluded"])
        self.assertTrue(row["wait"]["forced_failure"])
        self.assertFalse(row["wait"]["end"])
        self.assertEqual(row["wait"]["steps"], 25)

    def test_an_unexplained_truncated_recording_is_not_counted_as_failure(self):
        result = replay_branch(Fixture(), sample(), self.actions[:25], self.trace[:25], 40, 20)
        self.assertFalse(result["prefix_exact"])
        self.assertIsNone(result["end"])

    def test_calibration_uses_only_eligible_scores_including_fallback(self):
        rows = [(self.steps, np.array([0.2, 0.9, 0.95, 1.0]), 40),
                (self.steps, np.array([0.2, 0.2, 0.3, 1.0]), 40)]
        threshold, timing = select_threshold(rows)
        self.assertEqual(threshold, 0.3)
        self.assertEqual(timing, 0.625)

    def test_confirmed_trigger_needs_two_early_scores_and_charges_for_both(self):
        steps, scores, cost = confirm_scores(
            np.arange(10, 81, 10), np.array([0.9, 0.9, 0.9, 0.2, 0.9, 0.9, 0.9, 0.9]),
            np.ones(8), 100,
        )
        np.testing.assert_array_equal(steps, [40, 50, 60, 70, 80])
        self.assertEqual(choose_trigger(steps, scores, 0.8, 100), 60)
        self.assertEqual(cost[steps <= 60].sum(), 4.0)

    def test_opportunity_report_keeps_shared_fallbacks_in_denominator(self):
        rows = []
        for family, now, wait, k in (
            ("CubeHandover", True, False, 10),
            ("StackTwoBlocks", False, True, 10),
            ("LiftTray", True, True, 0),
        ):
            rows.append(dict(tag=family, family=family, K=k, excluded=False,
                             now=dict(end=now, common_end=now, steps=20),
                             wait=dict(end=wait, common_end=wait, steps=20 + k)))
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            write_jsonl(directory / "pairs.jsonl", rows)
            write_json(directory / "locked_config.json", dict(threshold=.8, calibration_mean_deadline_fraction=.6))
            with redirect_stdout(StringIO()):
                report(directory)
            with (directory / "metrics.csv").open() as stream:
                results = list(csv.DictReader(stream))
            self.assertEqual(results[0]["valid"], "3")
            self.assertEqual(results[0]["triggered"], "2")
            self.assertEqual(results[0]["bound_pp"], "33.333")
            self.assertTrue(all(float(row["bound_pp"]) == 0 for row in results[1:]))


if __name__ == "__main__":
    unittest.main()
