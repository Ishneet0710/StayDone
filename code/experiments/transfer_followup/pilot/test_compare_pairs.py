"""Small synthetic checks for the two-stop comparison."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import compare_pairs as probe


class ComparePairs(unittest.TestCase):
    def test_missing_source_classes(self):
        x = np.array([[0., 1.], [1., 0.]])
        p = probe.probabilities(x, np.array([1, 1]), x, 4)
        np.testing.assert_array_equal(p, [[0, 1, 0, 0], [0, 1, 0, 0]])
        p = probe.probabilities(x, np.array([0, 3]), x, 4)
        np.testing.assert_array_equal(p[:, 1:3], 0)
        np.testing.assert_allclose(p.sum(1), 1)

    def test_held_task_labels_cannot_change_its_predictions(self):
        rows = [dict(task=t, current=bool(i % 2), stop=i > 1, defer=bool(i % 2),
                     baseline=.4) for t in ("a", "b", "c") for i in range(4)]
        x = np.tile(np.eye(4), (3, 1))
        before = probe.decisions(rows, x)
        for row in rows[:4]:
            row.update(current=True, stop=False, defer=False)
        after = probe.decisions(rows, x)
        for a, b in zip(before[:4], after[:4]):
            self.assertEqual(a["early"], b["early"])
            np.testing.assert_allclose(a["probabilities_00_01_10_11"],
                                       b["probabilities_00_01_10_11"])

    def test_matched_random_conditions_on_task(self):
        rows = [dict(task=t, step=260, later_step=390, early={"choice": early},
                     stop=early, defer=not early)
                for t, early in [("a", True), ("a", False), ("b", True)]]
        result = probe.summarize(rows)["choice"]
        self.assertEqual(result["successes"], 3)
        self.assertEqual(result["rescues_vs_late"], 2)
        self.assertEqual(result["harms_vs_late"], 0)
        self.assertEqual(result["expected_random_successes"], 2)

    def test_cache_identity_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "libero_object_02_006"
            pairs = [dict(step=t, later_step=t + 130, current=False, stop=True,
                          defer=False, clip_id=str(t)) for t in (260, 390)]
            (root / "labels.json").write_text(json.dumps({key: pairs}))
            recs = [dict(step=t, clip_id=str(t), split="train", baseline=.6)
                    for t in (260, 390)]
            def write():
                np.savez(root / (key + ".npz"), records=json.dumps(recs), features=np.eye(2))
            write()
            rows, features = probe.load(root, root)
            self.assertEqual([r["task"] for r in rows], ["libero_object_02"] * 2)
            np.testing.assert_equal(features, np.eye(2))
            recs[0]["clip_id"] = "old"
            write()
            with self.assertRaisesRegex(ValueError, "mismatch"):
                probe.load(root, root)


if __name__ == "__main__":
    unittest.main()
