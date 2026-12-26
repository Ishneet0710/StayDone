import unittest

import numpy as np

from unseen_families import FAMILIES, FAMILY, LIMITS, earliest_good, evaluate, training_rows, undone

STEPS = np.arange(40, 521, 40)
TASKS = ["libero_goal/01", "libero_goal/05", "libero_goal/06", "libero_goal/09", "libero_10/05", "libero_10/09"]


def row(task, i, rng, done, undo, switch=None):
    held = (np.arange(13) >= done) & (np.arange(13) < undo)
    x = np.c_[np.where(held, 1.0, -1.0), rng.normal(0, .1, 13), np.ones(13)]
    return dict(name=f"{task}-{i}-{switch}", task=task, switch=switch, steps=STEPS, now=held, held=held,
                judge=rng.random(13), x=x / np.linalg.norm(x, axis=1, keepdims=True))


def toy(switched=True, per_task=6):
    rng = np.random.default_rng(0)
    rows = [row(t, i, rng, 1 + 2 * k, 3 + 2 * k) for k, t in enumerate(TASKS) for i in range(per_task)]
    if switched:
        rows += [row(t, i, rng, 2, 5, TASKS[(k + 1) % 6]) for k, t in enumerate(TASKS) for i in range(2)]
    return rows


class UnseenFamilies(unittest.TestCase):
    def test_every_task_has_one_family(self):
        expected = {f"{s}/{i:02d}" for s in LIMITS for i in range(10)}
        self.assertEqual(set(FAMILY), expected)
        self.assertEqual(sum(map(len, FAMILIES.values())), 40)

    def test_model_transfers_where_a_timer_cannot(self):
        r = evaluate(toy())
        self.assertEqual(r["after_hold"]["success"], 1.0)
        self.assertEqual(r["after_hold_switch"]["success"], 1.0)
        self.assertLess(r["timer"]["success"], 0.6)
        self.assertEqual(r["after_hold"]["ranks_held_above"]["undone"], 1.0)

    def test_left_out_labels_cannot_change_the_decision(self):
        rows, task = toy(), TASKS[2]
        before = evaluate(rows)
        for r in rows:
            if r["task"] == task:
                r["held"] = r["now"] = np.zeros(13, bool)
        after = evaluate(rows)
        for m in ("timer", "judge", "current_state", "after_hold", "after_hold_switch"):
            self.assertEqual(before[m]["step_by_task"][task], after[m]["step_by_task"][task])
            self.assertEqual(after[m]["success_by_task"][task], 0)

    def test_switched_rollouts_train_only_and_never_show_the_left_out_task(self):
        rows = toy()
        self.assertNotIn("after_hold_switch", evaluate(toy(switched=False)))
        self.assertTrue(all(r["switch"] is None for r in training_rows(rows, ("push plate",), False)))
        kept = training_rows(rows, ("push plate",), True)
        self.assertTrue(any(r["switch"] for r in kept))
        self.assertTrue(all(TASKS[1] not in (r["task"], r["switch"]) for r in kept))

    def test_earliest_setting_within_the_slack(self):
        held = np.array([[False, True, True]] * 4)
        choices = np.array([[0] * 4, [1] * 4, [2] * 4])
        self.assertEqual(earliest_good(choices, held, np.array(["a"] * 4)), 1)

    def test_undone_needs_an_earlier_success(self):
        self.assertEqual(undone(np.array([[False, True, False, True, False]])).tolist(), [[False, False, True, False, True]])


if __name__ == "__main__":
    unittest.main()
