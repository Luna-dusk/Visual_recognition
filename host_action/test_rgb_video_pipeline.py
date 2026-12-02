"""Acceptance invariants for the RGB fallback, especially missing predictions."""
import unittest

import numpy as np

from rgb_video_pipeline import LABELS, TARGETS, STEPS, metrics, window_times


class AcceptanceTests(unittest.TestCase):
    def segment(self, label, index):
        return {'id': str(index), 'allowed_labels': [label], 'windows': []}

    def probability(self, label):
        probability = np.zeros(len(LABELS))
        probability[LABELS.index(label)] = 1
        return probability

    def test_missing_detection_is_failure_in_denominator(self):
        segments = [self.segment('standing', i) for i in range(2)]
        result = metrics(segments, {'0': [self.probability('standing')]})
        self.assertEqual(result['target_segment_count'], 2)
        self.assertEqual(result['target_accuracy_including_unknown'], .5)
        self.assertEqual(result['unknown_fine_segments'], 1)

    def test_perfect_subset_cannot_pass_seven_class_acceptance(self):
        result = metrics([self.segment('standing', 0)], {'0': [self.probability('standing')]})
        self.assertEqual(result['target_accuracy_including_unknown'], 1.)
        self.assertFalse(result['public_thresholds_passed'])

    def test_all_seven_supported_and_correct_can_pass(self):
        segments = [self.segment(label, i) for i, label in enumerate(TARGETS)]
        probabilities = {str(i): [self.probability(label)] for i, label in enumerate(TARGETS)}
        self.assertTrue(metrics(segments, probabilities)['public_thresholds_passed'])

    def test_high_overall_accuracy_cannot_hide_failed_rare_class(self):
        labels = ['standing'] * 100 + [label for label in TARGETS if label != 'standing']
        segments = [self.segment(label, i) for i, label in enumerate(labels)]
        probabilities = {str(i): [self.probability('standing' if label == 'curled_up' else label)]
                         for i, label in enumerate(labels)}
        result = metrics(segments, probabilities)
        self.assertGreater(result['target_accuracy_including_unknown'], .85)
        self.assertEqual(result['per_class']['curled_up']['recall'], 0.)
        self.assertFalse(result['public_thresholds_passed'])

    def test_windows_never_include_unlabelled_context(self):
        for start, end in [(3., 3.8), (0., 5.), (80., 81.2)]:
            for values in window_times(start, end):
                self.assertEqual(len(values), STEPS)
                self.assertGreaterEqual(min(values), start)
                self.assertLessEqual(max(values), end + .00001)
        self.assertEqual(window_times(1., 1.2), [])

    def class_counts(self, right_counts, support=100):
        segments, probabilities = [], {}
        for label, right in zip(TARGETS, right_counts):
            for index in range(support):
                uid = str(len(segments))
                segments.append(self.segment(label, uid))
                if index < right:
                    probabilities[uid] = [self.probability(label)]
        return metrics(segments, probabilities)

    def test_old_85_80_target_no_longer_passes(self):
        result = self.class_counts([85] * len(TARGETS))
        self.assertFalse(result['public_thresholds_passed'])
        self.assertEqual(result['acceptance']['overall_accuracy_min'], .95)
        self.assertEqual(result['acceptance']['per_target_recall_min'], .9)

    def test_94_percent_fails_despite_all_recalls_above_90(self):
        result = self.class_counts([94] * len(TARGETS))
        self.assertFalse(result['public_thresholds_passed'])

    def test_exact_new_boundaries_pass(self):
        # 665 / 700 = 95%, and the weakest action has exactly 90% recall.
        result = self.class_counts([90, 95, 96, 96, 96, 96, 96])
        self.assertEqual(result['target_accuracy_including_unknown'], .95)
        self.assertTrue(result['public_thresholds_passed'])

    def test_one_action_at_89_fails_even_with_high_overall_accuracy(self):
        result = self.class_counts([89] + [100] * (len(TARGETS) - 1))
        self.assertGreater(result['target_accuracy_including_unknown'], .95)
        self.assertFalse(result['public_thresholds_passed'])


if __name__ == '__main__':
    unittest.main()
