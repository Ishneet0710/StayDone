import unittest
import numpy as np

from roboeval_replication import costs, decide, protocol, release_step, verify_trace
from roboeval_replication_log import BoundaryLog
from test_roboeval_timing import sample


class TestReplication(unittest.TestCase):
    def setUp(self):
        self.cfg = protocol()
        self.times = np.arange(0, 400, 8)
        self.lengths = np.full(50, 8)
        self.actions = np.zeros((400, 14))
        self.policy = np.zeros(50)
        self.scores = np.zeros(50)

    def choose(self):
        return decide(self.cfg, "CubeHandover", self.times, self.lengths, self.actions,
                      self.policy, self.scores)

    def test_earlier_and_later_first_pair_and_no_lookahead(self):
        self.scores[2:4] = self.cfg["robometer_threshold"]
        self.scores[19:21] = 1
        self.policy[0:2] = .5
        stops, triggers = self.choose()
        self.assertEqual([stops[k] for k in ("now", "one", "two", "three", "late_two", "policy")],
                         [24, 32, 40, 48, 176, 8])
        self.scores[21:] = 1
        self.policy[4:] = .7
        self.assertEqual(self.choose(), (stops, triggers))
        self.assertEqual((stops["shared"], stops["timer"]), (90, 101))
        for k, expected in {"now": (4, 4), "two": (5, 4), "late_two": (22, 2),
                            "policy": (2, 0), "timer": (13, 0)}.items():
            c = costs(k, dict(steps=stops[k]), triggers, self.times, [1] * 50, [1] * 21, self.cfg)
            self.assertEqual((c["requests"], c["scores"]), expected)

    def test_release_and_first_hold_command(self):
        self.actions[:2, 12] = 1
        self.actions[4:7, 13] = 1
        self.assertEqual(release_step(self.actions, self.cfg), 8)
        self.assertEqual(self.choose()[0]["release"], 13)
        self.actions[9:, 13] = 1
        self.assertEqual(self.choose()[0]["release"], 13)

    def test_fallback_missing_head_and_capped_wait(self):
        self.policy[:] = np.nan
        stops, _ = self.choose()
        self.assertNotIn("policy", stops)
        for k in ("now", "one", "two", "three", "late_two", "release"):
            self.assertEqual(stops[k], 400)
        self.scores[-2:] = 1
        stops, _ = self.choose()
        self.assertEqual([stops[k] for k in ("now", "one", "two", "three")], [392, 400, 400, 400])

    def test_real_intervals_and_pending_controls(self):
        self.times = np.array([0, 8, 17, 22, 31])
        self.lengths = np.array([8, 9, 5, 9, 9])
        self.policy = np.ones(5)
        self.scores = np.ones(5)
        self.assertEqual(self.choose()[0]["two"], 22)
        pending = np.zeros((5, 9, 14))
        verify_trace(sample(), self.actions[:40], self.times, self.lengths, pending)
        pending[1, 8, 13] = 1
        with self.assertRaises(AssertionError):
            verify_trace(sample(), self.actions[:40], self.times, self.lengths, pending)

    def test_completion_is_recorded_before_execution(self):
        log = BoundaryLog()
        obs = dict(rgb_head=np.zeros((3, 2, 2)), proprioception=np.zeros(14), proprioception_grippers=np.zeros(2))
        response = dict(actions_model=self.actions[:8], actions_env=self.actions[:8], infer_ms=120,
                        values=dict(completion_pred=np.array([.5])))
        log.capture(0, obs, response, self.actions[:8], None, None, .5, .13)
        response["values"]["completion_pred"][0] = .25
        self.assertEqual(log.rows[0]["completion_pred"], .5)


class TestPairedReplication(unittest.TestCase):
    def test_primary_is_candidate_minus_timer(self):
        from roboeval_replication_report import paired
        win = {"results": {"two": {"end": True}, "timer": {"end": False}}}
        tie = {"results": {"two": {"end": True}, "timer": {"end": True}}}
        result = paired({"task": [win] * 5 + [tie]}, "two", "timer")
        self.assertEqual((result["wins"], result["losses"], result["ties"]), (5, 0, 1))
        self.assertAlmostEqual(result["delta_pp"], 100 * 5 / 6)
        self.assertEqual(result["p"], .0625)
        self.assertEqual(paired({"task": [tie]}, "two", "timer")["p"], 1)

    def test_same_prefix_different_holds_and_repeated_timer(self):
        from dataclasses import replace
        from pathlib import Path
        from shutil import copy
        from tempfile import TemporaryDirectory
        from roboeval_replication import ROOT, evaluate
        from roboeval_timing import write_json
        from test_roboeval_timing import Fixture

        class Robot(Fixture):
            def step(self, action):
                obs, *result = super().step(action)
                obs["proprioception_grippers"] = np.zeros(2)
                return obs, *result

        with TemporaryDirectory() as temp:
            run = Path(temp)
            start = replace(sample(), directory=temp, deadline=400)
            copy(ROOT / "protocol.json", run / "protocol.json")
            for name in ("plans", "trace", "replication_scores"):
                (run / name).mkdir()
            actions = np.zeros((400, 14), dtype=np.float32)
            times = np.arange(0, 400, 8)
            np.savez(run / "plans" / (start.tag + ".npz"), t=times, K=np.full(50, 8),
                     pending_actions=actions.reshape(50, 8, 14), request_seconds=np.ones(50),
                     completion_pred=np.ones(50), proprioception=times[:, None], grippers=np.zeros((50, 2)))
            np.savez(run / "trace" / (start.tag + ".npz"), actions=actions, succ=np.arange(1, 401) >= 10)
            write_json(run / "replication_scores" / (start.tag + ".json"),
                       dict(tag=start.tag, times=times[:21].tolist(), seconds=[1] * 21, scores=[1] * 21))
            cfg = protocol()
            cfg["tasks"]["LiftTray"] = 90
            from unittest.mock import patch
            with patch("roboeval_replication.protocol", return_value=cfg):
                outcomes = evaluate(Robot(), start)["results"]
            self.assertEqual(outcomes["timer"], outcomes["shared"])
            self.assertEqual(outcomes["now"]["steps"], 8)
            self.assertEqual(outcomes["three"]["steps"], 32)
            self.assertFalse(outcomes["now"]["pred_at_stop"])
            self.assertTrue(outcomes["now"]["end"])
            self.assertEqual(outcomes["late_two"]["steps"], 176)
