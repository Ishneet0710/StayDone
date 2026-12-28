import unittest

import numpy as np

from summarize_options import OPTIONS, summarize


def rows(prob, n=400, repeats=4, seed=0):
    """prob(i) gives the success chance of each option in state i."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        p = prob(i)
        outcome = {o: (rng.random(repeats) < q).tolist() for o, q in zip(OPTIONS, p)}
        outcome["stop"] = outcome["stop"][:1]
        out.append(dict(task=f"t{i % 10}", seed=i, when=[0.4, 0.7, 1.0][i % 3], outcome=outcome))
    return out


class Options(unittest.TestCase):
    def test_luck_is_not_skill(self):
        r = summarize(rows(lambda i: (.5, 0, .5, .5)))["rules"]
        self.assertAlmostEqual(r["each state"]["success"], .5, delta=.03)
        self.assertGreater(r["each state, lucky"]["success"], .65)

    def test_a_real_choice_is_found(self):
        r = summarize(rows(lambda i: (0, 0, 1, 0) if i % 7 < 4 else (0, 0, 0, 1)))["rules"]
        self.assertEqual(r["each state"]["success"], 1.0)
        self.assertLess(r["best for task and time"]["success"], .7)

    def test_one_good_option_needs_no_chooser(self):
        r = summarize(rows(lambda i: (.2, 0, .9, .2)))
        self.assertLess(r["rules"]["each state"]["over_best_rule"][0], 0.01)
        self.assertGreater(r["rules"]["always back_up"]["over_continue"][1], .5)


if __name__ == "__main__":
    unittest.main()
