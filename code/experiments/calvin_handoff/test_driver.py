"""Checks the branching logic with a toy world. Needs numpy only."""
import unittest

import numpy as np

if __package__:
    from .driver import Runner, reversal, run_start
    from .pilot import manifest
    from .world import scene_state
else:
    from driver import Runner, reversal, run_start
    from pilot import manifest
    from world import scene_state


class ToyWorld:
    """Height rises by the command. Stacking needs a height of 6 or less at transfer, the drawer needs 8 or more."""
    text = {"stack_block": "stack", "place_in_drawer": "drawer"}

    def __init__(self, start):
        self.text = {**self.text, start["lift"]: "lift"}

    def reset(self, start, seed):
        self.state = dict(height=0.0, start=None, where="held")
        return {}

    def step(self, action):
        kind, value = action
        if kind == 0:
            self.state["height"] += value
        elif self.state["start"] is None:
            self.state["start"] = self.state["height"]
        h = self.state["start"]
        if kind == 1 and h <= 6:
            self.state["where"] = "stacked"
        if kind == 2 and h >= 8:
            self.state["where"] = "drawer"
        return {}, dict(self.state)

    def info(self):
        return dict(self.state)

    def achieved(self, task, before, after):
        if task.startswith("lift"):
            return after["height"] >= 5
        return after["where"] == {"stack_block": "stacked", "place_in_drawer": "drawer"}[task]

    def block(self, target, info):
        return {k: info["where"] == k for k in ("held", "stacked", "drawer")}

    def save(self):
        return dict(self.state)

    def load(self, saved):
        self.state = dict(saved)

    def drop(self, saved):
        pass

    def numbers(self):
        return np.array([self.state["height"]])


class ToyPolicy:
    def __init__(self):
        self.calls = []

    def query(self, obs, proprio, text, seed):
        self.calls.append((text, seed))
        row = np.zeros(10)
        row[:2] = {"lift": (0, 1), "stack": (1, 0), "drawer": (2, 0)}[text]
        return np.tile(row, (10 if text == "lift" else 20, 1))


class Driver(unittest.TestCase):
    def test_same_grasp_can_need_different_handoffs(self):
        start, policy = manifest()[0], ToyPolicy()
        run = Runner(ToyWorld(start), policy, lambda r: (int(r[0]), r[1]), lambda obs: np.zeros(20))
        result = run_start(run, start)
        self.assertEqual((result["lifted_at"], result["remaining"], result["replay_error"]), (5, 5, 0.0))
        wins = {(b["destination"], b["prefix"]) for b in result["branches"] if b["settled"]}
        self.assertEqual(wins, {("stack_block", 0), ("place_in_drawer", 3), ("place_in_drawer", 5)})
        self.assertTrue(result["reversal"])
        self.assertEqual(result["holds"], {"0": True, "3": True, "5": True})
        # All six branches ask their first question with the same random draw.
        seeds = [seed for text, seed in policy.calls if text != "lift"]
        self.assertEqual(seeds.count(min(seeds)), len(result["branches"]))

    def test_missed_lift_is_a_failed_start(self):
        start = manifest()[0]
        run = Runner(ToyWorld(start), ToyPolicy(), lambda r: (int(r[0]), r[1]), lambda obs: np.zeros(20))
        result = run_start(run, start, lift_budget=3)
        self.assertIsNone(result["lifted_at"])
        self.assertNotIn("branches", result)

    def test_reversal_needs_disjoint_wins(self):
        def b(d, p, s):
            return dict(destination=d, prefix=p, settled=s)
        self.assertFalse(reversal([b("a", 0, True), b("b", 0, True), b("b", 3, True)]))
        self.assertFalse(reversal([b("a", 0, True), b("b", 0, False)]))
        self.assertTrue(reversal([b("a", 0, True), b("b", 0, False), b("b", 3, True)]))

    def test_reset_state_matches_the_start(self):
        for start in manifest():
            state = scene_state(start, start["reset_seed"])
            self.assertTrue(np.array_equal(state, scene_state(start, start["reset_seed"])))
            self.assertEqual(state[1], 0.22)
            blocks = state[6:].reshape(3, 6)[:, :3]
            self.assertEqual(len({tuple(b) for b in blocks}), 3)


if __name__ == "__main__":
    unittest.main()
