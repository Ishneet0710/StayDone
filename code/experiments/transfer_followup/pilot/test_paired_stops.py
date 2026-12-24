"""Synthetic checks for the training archive reader. No robot or weights."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import paired_stops as paired


def fixture():
    meta = dict(suite="libero_object", task_id=0, split="train", attempt=0,
                instruction="put the object in the bowl",
                hold_success={"260": True, "270": True, "390": False, "520": True})
    holds = np.zeros((4, 100), dtype=np.uint8)
    holds[:, -1] = [1, 1, 0, 1]
    data = dict(trace=np.zeros(520, dtype=np.uint8), hold_traces=holds,
                hold_steps=np.array([260, 270, 390, 520]))
    return data, meta


class PairedStops(unittest.TestCase):
    def test_camera_clock_ignores_extra_events(self):
        fixed = np.r_[1, np.arange(10, 521, 10)]
        events = np.sort(np.r_[fixed, 12, 103, 249, 269, 381, 399])
        for t in (260, 390):
            times = fixed[paired.frame_indices(fixed, t)]
            np.testing.assert_array_equal(times, events[paired.frame_indices(events, t)])
            self.assertEqual((len(times), max(times)), (8, t))
            with self.assertRaises(ValueError):
                paired.frame_indices(events[events != t], t)

    def test_same_reset_can_teach_both_directions(self):
        data, meta = fixture()
        first, second = paired.labels(data, meta)
        self.assertEqual(first, dict(step=260, later_step=390, current=False,
                                     stop=True, defer=False))
        self.assertEqual(second, dict(step=390, later_step=520, current=False,
                                      stop=False, defer=True))
        data["hold_traces"][2, -1] = 1
        with self.assertRaises(ValueError):
            paired.labels(data, meta)

    def test_both_types_of_ties(self):
        rows = [dict(stop=a, defer=b) for a, b in
                [(1, 0), (1, 0), (0, 1), (0, 0), (1, 1)]]
        self.assertEqual(paired.coverage(rows), dict(
            n=5, stop_only=2, defer_only=1, neither=1, both=1, stop_success=3,
            defer_success=2, hindsight_success=4, extra_over_best_fixed=1))

    def test_clip_export_and_reset_checks(self):
        data, meta = fixture()
        ok, frame = cv2.imencode(".jpg", np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertTrue(ok)
        steps = np.r_[1, np.arange(10, 521, 10)]
        data.update(frame_steps=steps, jpeg=np.tile(frame.ravel(), len(steps)),
                    jpeg_offsets=np.arange(len(steps) + 1) * frame.size)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "libero_object_00_000.npz"
            np.savez(root / name, metadata=json.dumps(meta), **data)
            target = root / "prepared"
            with self.assertRaisesRegex(ValueError, "duplicate"):
                paired.prepare([root, root], target)
            with self.assertRaisesRegex(ValueError, "40 training resets"):
                paired.prepare([root], target)
            self.assertFalse(target.exists())
            with patch.object(paired, "TRAINING_TASKS", {("libero_object", 0)}), \
                    patch.object(paired, "RESETS_PER_TASK", 1):
                report = paired.prepare([root], target, export_clips=True)
            self.assertEqual((report["resets"], report["pairs"]), (1, 2))
            self.assertEqual(report["extra_over_task_and_time"], 0)
            with np.load(target / "clips" / name, allow_pickle=False) as saved:
                self.assertEqual(saved["clips"].shape, (2, 8, 8, 8, 3))
                records = json.loads(str(saved["records"]))
                pairs = json.loads((target / "labels.json").read_text())[Path(name).stem]
                self.assertEqual(records, [dict(instruction=meta["instruction"], step=t,
                                                split="train", clip_id=p["clip_id"])
                                           for t, p in zip((260, 390), pairs)])


if __name__ == "__main__":
    unittest.main()
