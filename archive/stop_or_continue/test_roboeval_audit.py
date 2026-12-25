from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase

from roboeval_audit import summarize


def pair(now, wait, k=8):
    return dict(K=k, now=dict(steps=160, end=now, common_end=now),
                wait=dict(steps=160 + k, end=wait, common_end=wait))


class TestAudit(TestCase):
    def test_global_disagreement_may_reflect_only_task_identity(self):
        groups = {"cube": [pair(True, False)], "stack": [pair(False, True)]}
        with redirect_stdout(StringIO()):
            self.assertEqual(summarize(groups, ["now", "wait"]), (0, 2))

    def test_within_task_minima_and_fallback_denominator(self):
        groups = {"cube": [pair(True, False), pair(False, True), pair(True, True, 0)],
                  "stack": [pair(False, True), pair(False, False, 0)]}
        with redirect_stdout(StringIO()):
            self.assertEqual(summarize(groups, ["now", "wait"]), (1, 5))


class TestSimpleTimers(TestCase):
    def test_fitting_prefers_the_first_tied_maximum(self):
        from roboeval_timers import GRID, fit

        counts = [0] * len(GRID)
        counts[8] = counts[14] = 6
        self.assertEqual(fit(counts), 90)
        counts[8] -= 1
        self.assertEqual(fit(counts), 150)


class TestArchivedResults(TestCase):
    def test_paired_protocols_agree_at_identical_absolute_stops(self):
        from roboeval_audit import DEFAULT, FAMILIES, HORIZONS, SIMPLE, TIMERS, verify_task

        with redirect_stdout(StringIO()):
            for family in FAMILIES:
                locked = verify_task(DEFAULT, family)
                early = verify_task(DEFAULT, family, early=True)
                for original, alternative in zip(locked, early, strict=True):
                    self.assertEqual(original["tag"], alternative["tag"])
                    self.assertLessEqual(alternative["t"], original["t"])
                    seen = {}
                    for row in (original, alternative):
                        for key in (*HORIZONS, "deadline", "timer_60", *TIMERS, *SIMPLE):
                            b = row[key]
                            observed = (b["pred_at_stop"], b["hold"], b["end"])
                            self.assertEqual(seen.setdefault(b["steps"], observed), observed)
