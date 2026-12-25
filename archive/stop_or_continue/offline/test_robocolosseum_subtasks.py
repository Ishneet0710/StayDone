from unittest import TestCase

from robocolosseum_subtasks import summarize


def sample(i, outcome, scores, annotated=True):
    return dict(episode=i, annotated=annotated, outcome=outcome,
                subtask_scores={str(k): x for k, x in enumerate(scores, 1)})


class TestSubtasks(TestCase):
    def test_unannotated_default_failure_is_excluded(self):
        counts = summarize("microwave", [sample(1, "failure", [], False)])
        self.assertEqual((counts["excluded"], counts["annotated"], counts["failure"]), (1, 0, 0))

    def test_either_cup_drop_counts_once(self):
        rows = [sample(1, "partial", [1, 0, 1, 0]), sample(2, "partial", [1, 1, 0, 1]),
                sample(3, "success", [1, 1, 1, 1]), sample(4, "partial", [1, 1, 0, 0])]
        counts = summarize("cups", rows)
        self.assertEqual((counts["milestone"], counts["milestone_without_full_success"]), (3, 2))

    def test_malformed_annotations_are_rejected(self):
        row = sample(1, "partial", [1, 1, 1, 0])
        for rows in ([row, row], [sample(1, "success", [1, 1, 1, 0])], [sample(1, "partial", [1, 0])]):
            with self.assertRaises(ValueError):
                summarize("drawer", rows)
