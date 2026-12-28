import unittest

import numpy as np

from export_views import VIEWS, picks
from summarize_views import report, threshold


class Views(unittest.TestCase):
    def test_picks(self):
        names = ["start"] + [f"first_{10 * i}" for i in range(1, 10)] + ["done_near", "done_home", "same_10"]
        rows = dict(zip(VIEWS, picks(names)))
        self.assertEqual({names[i] for i in rows["still/done_home"]}, {"done_home"})
        self.assertEqual({names[i] for i in rows["still/undone_away"]}, {"first_50"})
        for view, last in (("film/undone_away", "first_50"), ("film/done_away", "done_near"), ("film/done_home", "done_home")):
            self.assertEqual((len(rows[view]), names[rows[view][0]], names[rows[view][-1]]), (8, "start", last))
            self.assertEqual(rows[view], sorted(rows[view]))

    def test_threshold(self):
        self.assertEqual(threshold(np.array([.8, .9]), np.array([.1, .3])), .8)

    def test_detector_that_follows_the_arm(self):
        n, tasks = 6, np.array(["a", "a", "a", "b", "b", "b"])
        score = {f"{k}/{v}": np.full(n, x) for k in ("still", "film")
                 for v, x in dict(undone_home=.1, undone_away=.2, done_away=.9, done_home=.1).items()}
        r = report(score, tasks, "still", np.random.default_rng(0))
        self.assertEqual((r["called_done/done_away"][0], r["called_done/done_home"][0]), (1, 0))
        self.assertEqual((r["done_away_above_done_home"][0], r["done_home_above_undone_home"][0]), (1, .5))


if __name__ == "__main__":
    unittest.main()
