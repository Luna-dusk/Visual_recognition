"""Regression cases for independent RGB, dropped frames and person identity."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from predict_tracked_actions import classify_posture
from stream_action_state import RGBHistory, DecisionFilter, TrackHistory


class StreamStateTests(unittest.TestCase):
    def history(self, identities):
        history = RGBHistory()
        for index, ids in enumerate(identities):
            history.append(index / 6, np.full((2, 2, 3), index, dtype=np.uint8), ids)
        return history

    def test_rgb_window_survives_no_person_or_skeleton_detection(self):
        result = self.history([[]] * 8).window()
        self.assertEqual(result['frames'].shape, (8, 2, 2, 3))
        self.assertIsNone(result['consistent_track_id'])
        self.assertLessEqual(result['end_s'], 7 / 6)

    def test_person_change_does_not_assign_scene_action_to_new_person(self):
        result = self.history([[4]] * 4 + [[8]] * 4).window()
        self.assertIsNone(result['consistent_track_id'])

    def test_only_same_single_identity_can_receive_scene_action(self):
        self.assertEqual(self.history([[4]] * 8).window()['consistent_track_id'], 4)
        self.assertIsNone(self.history([[4, 8]] * 8).window()['consistent_track_id'])
        self.assertIsNone(self.history([[4]] * 7 + [[]]).window()['consistent_track_id'])

    def test_long_gap_and_timestamp_rollback_discard_old_video(self):
        for timestamp in [4., .1]:
            history = self.history([[4]] * 8)
            history.append(timestamp, np.zeros((2, 2, 3), np.uint8), [4])
            self.assertIsNone(history.window())

    def test_sparse_frames_cannot_be_duplicated_to_fake_motion(self):
        history = RGBHistory()
        for index in range(8):
            history.append(index / 3, np.zeros((2, 2, 3), np.uint8), [4])
        self.assertIsNone(history.window())

    def test_missing_or_low_score_cannot_hold_previous_label(self):
        policy = DecisionFilter(.7, 2)
        self.assertEqual(policy.update('standing', .9), 'unknown_unconfirmed')
        self.assertEqual(policy.update('standing', .9), 'standing')
        self.assertEqual(policy.update(), 'unknown_missing')
        self.assertEqual(policy.update('standing', .9), 'unknown_unconfirmed')
        self.assertEqual(policy.update('standing', .2), 'unknown_low_confidence')
        self.assertEqual(policy.update('standing', float('nan')), 'unknown_low_confidence')

    def test_short_fall_evidence_is_not_deleted_by_posture_confirmation(self):
        self.assertEqual(DecisionFilter(.7, 3).update('fall_event', .9), 'fall_event')

    def test_pose_history_cannot_span_occlusion(self):
        state = TrackHistory()
        state.append(0., np.zeros(56), ('previous center', 1))
        state.prepare(1.)
        self.assertEqual(len(state.times), 0)
        self.assertIsNone(state.previous)

    def test_rgb_posture_requires_box_but_no_keypoints(self):
        classifier = Mock()
        classifier.names = {0: 'prone'}
        classifier.predict.return_value = [SimpleNamespace(probs=SimpleNamespace(top1=0, top1conf=.9))]
        result = classify_posture(classifier, np.zeros((100, 100, 3), np.uint8), [10, 10, 80, 90], 'cpu', .7)
        self.assertEqual(result['label'], 'prone')
        classifier.predict.assert_called_once()
        classifier.reset_mock()
        result = classify_posture(classifier, np.zeros((100, 100, 3), np.uint8), [110, 10, 120, 90], 'cpu', .7)
        self.assertEqual(result['label'], 'unknown_invalid_crop')
        classifier.predict.assert_not_called()


if __name__ == '__main__':
    unittest.main()
