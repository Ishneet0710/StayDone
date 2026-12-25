import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from summarize_dense import load, summarize


class DenseSummary(unittest.TestCase):
    def test_timers_and_perfect_stop(self):
        a = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=bool)
        b = np.array([[0, 1, 1], [0, 1, 1]], dtype=bool)
        r = summarize({"a": a, "b": b})
        self.assertEqual(r["generic_stop_index"], 1)
        self.assertAlmostEqual(r["best_generic_timer"], 3 / 6)
        self.assertAlmostEqual(r["best_per_task_timer"], 4 / 6)
        self.assertAlmostEqual(r["perfect_stop"], 5 / 6)
        self.assertAlmostEqual(r["run_to_the_end"], 2 / 6)

    def test_load_uses_the_end_of_the_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            holds = np.ones((2, 100), dtype=np.uint8)
            holds[1, -1] = 0
            np.savez(Path(tmp) / "x_00_000.npz", hold_steps=np.array([2, 4]), hold_traces=holds,
                     trace=np.array([0, 1, 1, 1], dtype=np.uint8),
                     metadata=json.dumps(dict(suite="x", task_id=0, instruction="do it")))
            tasks, grid, changed, checks = load(Path(tmp))
            self.assertEqual((grid, changed, checks), ([2, 4], 1, 2))
            self.assertEqual(tasks["x/00 do it"].tolist(), [[True, False]])


if __name__ == "__main__":
    unittest.main()
