import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import prepare


def fake_run(root, stem, length):
    t = np.arange(10, length + 1, 10)
    rows = [cv2.imencode(".jpg", np.full((32, 32, 3), s % 250, np.uint8))[1].reshape(-1) for s in t]
    packed = np.zeros((len(t), max(map(len, rows))), np.uint8)
    for i, r in enumerate(rows):
        packed[i, :len(r)] = r
    (root / "frames").mkdir(exist_ok=True)
    data = {c: packed for c in prepare.CAMERAS} | {f"{c}_len": np.array([len(r) for r in rows]) for c in prepare.CAMERAS}
    np.savez(root / "frames" / f"{stem}.npz", t=t, succ=np.arange(1, length + 1) > 100, **data)


class Prepare(unittest.TestCase):
    def test_names_and_limits(self):
        self.assertEqual(prepare.describe("pick_single_book_from_table_5000001_r2"),
                         dict(policy="rho", task="pick_single_book_from_table", seed=5000001, attempt=2, limit=250))
        self.assertEqual(prepare.describe("StackSingleBookShelf_3000001_r0")["limit"], 800)

    def test_checks_include_the_limit(self):
        for limit in (200, 250, 300, 400, 800):
            c = prepare.checks(limit, 10000)
            self.assertIn(limit, c)
            self.assertLessEqual(c[-1], 1.5 * limit)
        self.assertEqual(prepare.checks(250, 137)[-1], 130)

    def test_history_never_looks_ahead(self):
        t = np.arange(10, 380, 10)
        for stop in (10, 50, 370):
            self.assertEqual(t[prepare.history(t, stop)[-1]], stop)
            self.assertLessEqual(t[prepare.history(t, stop)].max(), stop)
        with self.assertRaises(ValueError):
            prepare.history(t, 45)

    def test_scores_line_up_with_labels(self):
        seen = {}

        class Scorer:  # Stands in for the GPU model: returns the brightness of the first and last frame it is given.
            def __init__(self, model): pass
            def __call__(self, clip, text, name):
                seen[name] = text
                return clip[-1].mean() / 250, np.array([clip[0].mean(), clip[-1].mean()])

        sys.modules["score"] = types.SimpleNamespace(Scorer=Scorer)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            fake_run(d, "lift_pot_5000000_r0", 375)
            fake_run(d, "PackBox_3000000_r0", 130)
            prepare.labels(types.SimpleNamespace(input=d, output=d / "out/labels.json"))
            for w in (0, 1):
                prepare.score(types.SimpleNamespace(input=d, output=d / "scores", model="", worker=w, workers=2))
            labels = json.loads((d / "out/labels.json").read_text())
            self.assertEqual(set(labels), {"lift_pot_5000000_r0", "PackBox_3000000_r0"})
            for name, r in labels.items():
                with np.load(d / "scores" / f"{name}.npz") as z:
                    self.assertEqual(z["steps"].tolist(), r["steps"])
                    np.testing.assert_allclose(z["features"][:, 1], np.array(r["steps"]) % 250, atol=2)
                    np.testing.assert_allclose(z["features"][:, 0], 10, atol=2)
                self.assertEqual(r["now"], [s > 100 for s in r["steps"]])
            self.assertEqual(seen["PackBox_3000000_r0:20"], prepare.TASKS["pack_box"][2])


if __name__ == "__main__":
    unittest.main()
