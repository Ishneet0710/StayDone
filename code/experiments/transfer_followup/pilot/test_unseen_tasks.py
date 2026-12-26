import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from export_clips import export
from unseen_tasks import best_threshold, evaluate, first_pass


def toy(tasks=5, per_task=8, seed=0):
    """Completion time differs by task. One feature shows completion, so a model transfers and a timer does not."""
    rng, rows = np.random.default_rng(seed), []
    steps = np.arange(40, 521, 40)
    for t in range(tasks):
        for i in range(per_task):
            done = 1 + 2 * t
            held = (np.arange(13) >= done) & (np.arange(13) < done + 2)
            x = np.c_[np.where(held, 1.0, -1.0), rng.normal(0, .1, 13), np.ones(13)]
            rows.append(dict(name=f"{t}-{i}", task=f"libero_goal/{t:02d}", steps=steps, now=held, held=held,
                             judge=rng.random(13), x=x / np.linalg.norm(x, axis=1, keepdims=True)))
    return rows


class UnseenTasks(unittest.TestCase):
    def test_model_transfers_where_a_timer_cannot(self):
        r = evaluate(toy())
        self.assertEqual(r["after_hold"]["success"], 1.0)
        self.assertEqual(r["perfect_stop"]["success"], 1.0)
        self.assertLess(r["timer"]["success"], 0.5)
        self.assertGreater(r["after_hold"]["gain_over_timer"][1], 0)

    def test_left_out_labels_cannot_change_the_decision(self):
        rows, task = toy(), "libero_goal/02"
        before = evaluate(rows)
        for r in rows:
            if r["task"] == task:
                r["held"] = r["now"] = np.zeros(13, bool)
        after = evaluate(rows)
        for method in ("timer", "judge", "current_state", "after_hold"):
            self.assertEqual(before[method]["step_by_task"][task], after[method]["step_by_task"][task])
            self.assertEqual(after[method]["by_task"][task], 0)

    def test_first_pass_and_cautious_ties(self):
        score = np.array([[.1, .9, .2], [.1, .2, .3]])
        self.assertEqual(first_pass(score, .5).tolist(), [1, 2])
        held = np.array([[False, True, False], [False, False, True]])
        self.assertEqual(best_threshold(score, held, np.array(["a", "b"])), .9)

    def test_export_uses_the_regular_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            steps = np.array([1, 10, 20, 25, 30, 40])  # Step 25 is an event frame and must not appear.
            images = [cv2.imencode(".png", np.full((4, 4, 3), s, np.uint8))[1].reshape(-1) for s in steps]
            np.savez(root / "libero_goal_00_000.npz", frame_steps=steps, jpeg=np.concatenate(images),
                     jpeg_offsets=np.cumsum([0] + [len(i) for i in images]), hold_steps=np.array([40]),
                     hold_traces=np.ones((1, 100), np.uint8), trace=np.zeros(40, np.uint8),
                     metadata=json.dumps(dict(suite="libero_goal", task_id=0, split="train", instruction="x")))
            labels = export([root], root / "out")
            with np.load(root / "out/clips/libero_goal_00_000.npz") as data:
                self.assertEqual(data["clips"].shape, (1, 8, 4, 4, 3))
                self.assertEqual(set(data["clips"][0, :, 0, 0, 0].tolist()), {1, 10, 20, 30, 40})
            self.assertEqual(labels["libero_goal_00_000"]["held"], [True])
            self.assertEqual(labels["libero_goal_00_000"]["now"], [False])


if __name__ == "__main__":
    unittest.main()
