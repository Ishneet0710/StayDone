import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np

from roboeval_pending_development import SEEDS, THRESHOLD, causal_clip_at_boundary, score
from roboeval_plan_log import BoundaryLog, verify_smoke
from roboeval_timing import legacy_initial_fingerprint, read_jsonl, write_json, write_jsonl
from test_roboeval_timing import Fixture


class TestPlanLog(unittest.TestCase):
    def test_score_passes_string_path_and_uses_first_confirmed_eligible_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / "frames").mkdir()
            (run / "plans").mkdir()
            source = run / "source.json"
            write_json(source, {"threshold": THRESHOLD, "calibration_tags": list(range(18))})
            episodes = []
            for seed in SEEDS:
                tag = f"CubeHandover_{seed}_r0"
                episodes.append(dict(seed=seed, family="CubeHandover", termination="budget",
                                     cont=dict(tag=tag, norm_steps=400, init_hash="fixture")))
                np.savez(run / "plans" / f"{tag}.npz", t=[0, 8, 152, 160, 168], K=[8] * 5,
                         head=np.zeros((5, 3, 4, 4), dtype=np.uint8))
                np.savez(run / "frames" / f"{tag}.npz", t=[150], head=np.zeros((1, 3, 4, 4), dtype=np.uint8))
            write_jsonl(run / "episodes.jsonl", episodes)
            scorer = Mock(return_value=Mock(return_value=(THRESHOLD, None)))
            with patch.dict(sys.modules, score=SimpleNamespace(Scorer=scorer)):
                score(run, "CubeHandover", run / "checkpoint", source)
            scorer.assert_called_once_with(str(run / "checkpoint"))
            decisions = read_jsonl(run / "decisions.jsonl")
            self.assertEqual([(row["t"], row["K"], row["score_calls"]) for row in decisions],
                             [(160, 8, 2)] * len(SEEDS))
            with patch.dict(sys.modules, score=SimpleNamespace(Scorer=scorer)):
                with self.assertRaisesRegex(ValueError, "frozen decision protocol"):
                    score(run, "CubeHandover", run / "checkpoint", source, early=True)
                early = run / "early"
                early.mkdir()
                for item in ("episodes.jsonl", "frames", "plans"):
                    (early / item).symlink_to(run / item)
                score(early, "CubeHandover", run / "checkpoint", source, early=True, scorer=scorer.return_value)
                self.assertEqual([r["t"] for r in read_jsonl(early / "decisions.jsonl")], [8] * len(SEEDS))

    def setUp(self):
        self.observation = {"rgb_head": np.zeros((3, 4, 4), dtype=np.uint8),
                            "proprioception": np.zeros(14), "proprioception_grippers": np.zeros(2)}
        self.actions = np.zeros((4, 14), dtype=np.float32)
        self.actions[:2, 12:14] = [[0.9, 0.1], [0.2, 0.8]]
        self.issued = self.actions[:2].copy()
        self.issued[:, 12:14] = self.issued[:, 12:14] > 0.5

    def test_genuine_boundary_clip_uses_latest_live_frame_and_no_future(self):
        steps = np.array([10, 20, 30])
        frames = np.stack([np.full((3, 4, 4), step, dtype=np.uint8) for step in steps])
        live = np.full((3, 4, 4), 23, dtype=np.uint8)
        clip = causal_clip_at_boundary(frames, steps, live, 23)
        self.assertEqual(set(clip.flatten()), {10, 20, 23})
        np.testing.assert_array_equal(clip[-1], live.transpose(1, 2, 0))
        frames[2] = 99
        np.testing.assert_array_equal(clip, causal_clip_at_boundary(frames, steps, live, 23))

    def test_plan_snapshot_precedes_actions_and_checks_execution(self):
        log = BoundaryLog()
        response = dict(actions_model=self.actions, actions_env=self.actions, infer_ms=10)
        log.capture(0, self.observation, response, self.actions[:2], None, None, 0.5, 0.03)
        planned_next = np.zeros_like(self.actions)
        next_response = dict(actions_model=planned_next, actions_env=planned_next, infer_ms=10)
        queue = dict(chunk=self.actions, keep=2, executed=2)
        log.capture(2, self.observation, next_response, planned_next[:2], queue, self.issued[-1], 0.5, 0.04)
        self.actions[:] = 0  # Later observations/queue changes cannot alter the logged plan.
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "plans.npz"
            log.save(file, np.concatenate([self.issued, planned_next[:1]]))
            with np.load(file, allow_pickle=False) as archive:
                self.assertEqual(archive["K"].tolist(), [2, 2])
                self.assertEqual(archive["queue_present"].tolist(), [False, True])
                np.testing.assert_array_equal(archive["pending_actions"][0], self.issued)
                np.testing.assert_array_equal(archive["last_gripper_command"][1], self.issued[-1, 12:14])
                self.assertGreater(archive["queue_model_actions"][1, 0, 12], 0.5)
            with self.assertRaisesRegex(ValueError, "differs from the issued prefix"):
                log.save(Path(folder) / "corrupt.npz", np.zeros((4, 14), dtype=np.float32))

    def test_verify_smoke_replays_the_real_pending_prefix(self):
        class GripperFixture(Fixture):
            def step(self, action):
                obs, *result = super().step(action)
                obs["proprioception_grippers"] = np.zeros(2)
                return obs, *result

        env = GripperFixture()
        observation, _ = env.reset(8100000)
        fingerprint = legacy_initial_fingerprint(observation, env, "LiftTray")
        actions = np.zeros((200, 14), dtype=np.float32)
        log = BoundaryLog()
        for step in range(0, 200, 20):
            pending = actions[step:step + 20]
            current = {**self.observation, "proprioception": np.array([step])}
            response = dict(actions_model=pending, actions_env=pending, infer_ms=20)
            log.capture(step, current, response, pending, None, None, 0.5, 0.03)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "trace").mkdir()
            tag = "LiftTray_8100000_r0"
            write_jsonl(out / "episodes.jsonl", [{"family": "LiftTray", "seed": 8100000, "termination": "budget",
                                                 "cont": {"norm_steps": 200, "tag": tag, "init_hash": fingerprint}}])
            np.savez(out / "trace" / f"{tag}.npz", actions=actions, succ=np.arange(1, 201) >= 10)
            log.save(out / "plans" / f"{tag}.npz", actions)
            replay_lib = SimpleNamespace(make_envs_factory=lambda: lambda _: env)
            with patch.dict(sys.modules, replay_lib=replay_lib):
                verify_smoke(out)
            row = read_jsonl(out / "smoke_replay.jsonl")[0]
            self.assertEqual((row["t"], row["K"]), (100, 20))
            self.assertTrue(row["pending_plan_available"])
            self.assertEqual(row["now"]["checkpoint_fingerprint"], row["wait"]["checkpoint_fingerprint"])


if __name__ == "__main__":
    unittest.main()
