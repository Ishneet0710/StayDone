import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from observe import Episode, grippers, rows, summarize
from preflight import MANIFEST, inspect_snapshot


def vector(left, right):
    return [0.] * 6 + [left] + [0.] * 6 + [right]


class TestOfflineObserver(TestCase):
    def test_matches_and_lags(self):
        commands = [(1, 1)] + [(0, 1)]*3 + [(1, 0)]*3 + [(1, 1)] + [(1, 0)]*3 + [(1, 1)]*3
        states = [(1, 1)]*2 + commands[:-2]
        stream = [(8, i, i/30, vector(*a), vector(*s))
                  for i, (a, s) in enumerate(zip(commands, states))]
        first, second = summarize("drawer", stream + [(9, i, i/30, vector(1, 1), vector(1, 1))
                                                       for i in range(3)])
        self.assertEqual((first["first_command_frame"], first["second_command_frame"]), (7, 11))
        self.assertEqual((first["first_state_frame"], first["second_state_frame"]), (9, 13))
        self.assertEqual(first["second_gap_ms"], 66.67)
        self.assertIsNone(second["first_command_frame"])

    def test_jsonl_missing_state_event(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.jsonl"
            p.write_text("".join(json.dumps({"episode_index": 0, "frame_index": i, "timestamp": i/30,
                                            "action": vector(x, x), "observation.state": vector(1, 1)})
                                 + "\n" for i, x in enumerate([.2, .2, .2, .8, 1, 1])))
            record, = summarize("cups", rows(p))
            self.assertEqual(record["first_command_frame"], 3)
            self.assertIsNone(record["first_gap_ms"])
            self.assertIsNone(record["second_command_frame"])

    def test_reject_malformed_records(self):
        for data in (vector(0, 1)[:-1], vector(30, 60), vector(0, float("nan"))):
            with self.assertRaises(ValueError):
                grippers(data)
        ok = vector(0, 1)
        ep = Episode(0)
        ep.add(0, 1, ok, ok)
        for frame, timestamp in ((1, 1), (2, 2), (1, float("inf"))):
            with self.assertRaises(ValueError):
                ep.add(frame, timestamp, ok, ok)
        with self.assertRaises(ValueError):
            list(summarize("cups", []))
        with self.assertRaises(ValueError):
            list(summarize("cups", [(i, j, j/30, ok, ok) for i in (0, 1, 0) for j in range(2)]))


class TestOfflineInventory(TestCase):
    def test_digests(self):
        files = {"small": {"bytes": 2, "git_blob": hashlib.sha1(b"blob 2\0hi").hexdigest()},
                 "shard": {"bytes": 2, "sha256": hashlib.sha256(b"ok").hexdigest()}}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(len(inspect_snapshot(root, files)), 2)
            (root/"small").write_bytes(b"hi")
            (root/"shard").write_bytes(b"ok")
            self.assertFalse(inspect_snapshot(root, files, full=True))
            (root/"small").write_bytes(b"no")
            (root/"shard").write_bytes(b"no")
            self.assertEqual(len(inspect_snapshot(root, files)), 1)
            self.assertEqual(len(inspect_snapshot(root, files, full=True)), 2)

    def test_manifest(self):
        for task, item in json.loads(MANIFEST.read_text()).items():
            self.assertIn(f"assets/{task.title()}_joint_v21/norm_stats.json", item["files"])
            self.assertIn("params/manifest.ocdbt", item["files"])
            self.assertIn("train_config.py", item["files"])
            self.assertTrue(any("sha256" in s for s in item["files"].values()))
