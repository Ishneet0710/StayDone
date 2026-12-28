from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as E


def run(task, now, limit=50, length=None, judge=None, x=None):
    steps = np.arange(10, 10 * len(now) + 1, 10)
    now = np.array(now, bool)
    return dict(task=task, group=E.GROUP.get(task, task), steps=steps, now=now, limit=limit, length=length or int(steps[-1]),
                x=dict(judge=np.array(judge if judge is not None else now, float), robometer=x))


class Evaluate(unittest.TestCase):
    def test_a_run_that_ended_early_fails_at_the_limit(self):
        r = [run("a", [0, 1, 1], length=34)]
        self.assertEqual(E.outcome(r, [None]).tolist(), [False])
        self.assertEqual(E.outcome(r, [1]).tolist(), [True])
        self.assertEqual(E.timer(r, 0.8), [None])
        self.assertEqual(E.stop_steps(r, [None]).tolist(), [34])

    def test_rules_never_stop_after_the_limit(self):
        r = [run("a", [0, 0, 0, 0, 0, 1, 1])]
        self.assertEqual(E.first_pass(r, [r[0]["now"].astype(float)], 0.5), [None])
        self.assertEqual(E.outcome(r, [None]).tolist(), [False])
        self.assertEqual(E.timer(r, 1.0), [None])

    def test_the_left_out_task_does_not_set_its_own_timer(self):
        early = [run(t, [0, 1, 0, 0, 0]) for t in "abc" for _ in range(4)]
        late = [run("d", [0, 0, 0, 1, 0]) for _ in range(4)]
        x = np.random.default_rng(0).normal(size=(5, 3))
        for r in early + late:
            r["x"]["robometer"] = x
        stops, scores = E.evaluate(early + late, ["robometer"])
        result = E.report(early + late, stops, scores)
        self.assertEqual(result["borrowed_timer"]["by_task"], {"a": 1.0, "b": 1.0, "c": 1.0, "d": 0.0})
        self.assertEqual(result["own_timer"]["success"], 1.0)
        self.assertEqual(result["perfect_stop"]["success"], 1.0)
        self.assertEqual(result["run_to_limit"]["success"], 0.0)

    def test_books_are_left_out_together(self):
        seen = []
        original, E.fit = E.fit, lambda train, view: (seen.append({r["task"] for r in train}), lambda r: r["x"]["judge"])[1]
        try:
            E.evaluate([run(t, [0, 1, 0, 0, 0]) for t in ("pick_single_book_from_table", "stack_single_book_shelf", "a", "b")
                        for _ in range(2)], ["robometer"])
        finally:
            E.fit = original
        self.assertFalse(any(len(s & set(E.GROUP)) == 1 for s in seen))

    def test_motion_sees_only_the_past(self):
        a = np.random.default_rng(0).normal(size=(60, 14))
        b = a.copy()
        b[30:] += 5
        np.testing.assert_array_equal(E.motion(a, [10, 30], 50), E.motion(b, [10, 30], 50))


if __name__ == "__main__":
    unittest.main()
