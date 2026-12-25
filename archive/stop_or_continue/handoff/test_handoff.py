"""Synthetic contract tests for the simulator-independent components."""
import copy
import unittest

import numpy as np
import torch

from model import Handoff, decide, objective
from options import NATIVE, NOW, WAIT, FINISH, choices, locate
from panel import summarize


def case(name):
    # Two destinations require opposite choices even when A always succeeds.
    return dict(reset=name, goals=["left", "right"], status="paired",
                replay_ok=True, remaining=3, idle=4, b_seeds=[17, 18, 19, 20],
                valid=[1] * 4, y=[[[0, 0, 1, 0], [0, 1, 0, 0]] for _ in range(4)])


class Timing(unittest.TestCase):
    def test_skip_marker_and_hold_at_new_position(self):
        q = [[i] * 8 + [mode] for i, mode in enumerate([1, 0, 1, -1, 1])]
        f, plans = choices(q, window=2)
        self.assertEqual((f.before, f.remaining, f.idle), (1, 2, 2))
        self.assertEqual([plan.delay for plan in plans], [0, 2, 2, 4])
        events = []
        plans[NATIVE].issue(lambda u, m: events.append((u[0], m)),
                            lambda: len(events) + 10, events.append)
        self.assertEqual(events, [(1, 0), (2, 1), 12, 12])
        self.assertEqual(len(plans[WAIT].rows), 0)

    def test_committed_and_degenerate(self):
        self.assertIsNone(locate(np.asarray([1, 0, -.5])))
        self.assertIsNone(locate([-1, 1], committed=1))
        self.assertEqual(locate([1, 1, -1], committed=1).remaining, 1)
        _, p = choices([[0] * 8 + [-1]])
        self.assertEqual(p[NOW], p[WAIT])
        self.assertEqual(p[WAIT], p[FINISH])
        self.assertEqual(p[NATIVE].delay, 1)


class Panel(unittest.TestCase):
    def test_crossfit_and_denominator(self):
        miss = dict(reset="miss", goals=["left", "right"], status="no_trigger")
        stats = summarize([case("x"), miss], 2)
        self.assertEqual(stats["core"]["extra"]["mean"], .25)
        self.assertEqual(stats["mean_success"]["finish"], .25)
        self.assertEqual(stats["repeated_finish_wait_reversals"], ["x"])

    def test_reversals_must_repeat(self):
        a = case("a")
        for draw in a["y"][2:]:
            draw.reverse()
        b = copy.deepcopy(a)
        b["reset"] = "b"
        stats = summarize([a, b], 2)
        self.assertEqual(stats["repeated_finish_wait_reversals"], [])
        self.assertLess(stats["core"]["extra"]["mean"], 0)

    def test_incomplete_panels_cannot_pass(self):
        a = case("a")
        for bad in (dict(valid=[1, 0, 1, 1]), dict(remaining=0),
                    dict(replay_ok=False), dict(y=a["y"][:-1]),
                    dict(b_seeds=[1] * 4), dict(reset="a")):
            with self.assertRaises(ValueError):
                summarize([a, dict(case("b"), **bad)], 2)


class Learning(unittest.TestCase):
    def test_causal_mask_goal_symmetry_and_gradients(self):
        torch.manual_seed(123)
        model = Handoff(6, 3, 4, width=8)
        h, g, u = torch.randn(2, 3, 6), torch.randn(2, 2, 3), torch.randn(2, 5, 4)
        r, idle = torch.tensor([0, 3]), torch.tensor([3, 4])
        a, b, q = model(h, g, u, r, idle)
        u[0], u[1, 3:] = 99, 99
        a2, _, q2 = model(h, g.flip(1), u, r, idle)
        torch.testing.assert_close(a2, a)
        torch.testing.assert_close(q2, q.flip(1))
        torch.testing.assert_close(q[0, :, NOW], q[0, :, FINISH])
        torch.testing.assert_close(q[0, :, NOW], q[0, :, WAIT])
        self.assertTrue((q <= a.sigmoid()[:, None, :]).all())
        y = torch.tensor([np.zeros((4, 2, 4)).tolist(), case("a")["y"]])
        loss = objective((a, b, q), torch.ones_like(a), y)
        loss.backward()
        for param in model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_no_invalid_transfer_as_successor_negative(self):
        a = torch.zeros(1, 4, requires_grad=True)
        b = torch.zeros(1, 2, 4, requires_grad=True)
        out = a, b, a.sigmoid()[:, None, :] * b.sigmoid()
        objective(out, torch.zeros_like(a), torch.zeros(1, 4, 2, 4)).backward()
        self.assertTrue((b.grad == 0).all())
        self.assertTrue((a.grad > 0).all())

    def test_ties_keep_schedule(self):
        self.assertEqual(decide(torch.ones(4)).item(), NATIVE)
        self.assertEqual(decide(torch.tensor([.51, .3, .2, .50]), .02).item(), NATIVE)
        self.assertEqual(decide(torch.tensor([.8, .3, .2, .50]), .02).item(), NOW)


if __name__ == "__main__":
    unittest.main()
