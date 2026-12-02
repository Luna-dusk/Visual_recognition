from types import SimpleNamespace
import unittest

import numpy as np
import torch

from action_baseline import FEATURES, body_only, mirror_window, pose_features, windows_for_segment


class Boxes:
    def __init__(self, value):
        self.xyxy = torch.tensor(np.asarray(value)[None], dtype=torch.float32)

    def __len__(self):
        return len(self.xyxy)


def prediction(scale=1, shift=0):
    xy = np.array([[10 + i, 20 + 2 * i] for i in range(17)], dtype=np.float32)
    return SimpleNamespace(boxes=Boxes(np.array([0, 0, 50, 100]) * scale + shift),
                           keypoints=SimpleNamespace(xy=torch.from_numpy(xy * scale + shift)[None],
                                                     conf=torch.ones((1, 17))))


class SequenceTests(unittest.TestCase):
    def test_double_mirror_preserves_joints_confidence_and_motion(self):
        values = np.random.default_rng(42).normal(size=(20, FEATURES)).astype(np.float32)
        np.testing.assert_array_equal(mirror_window(mirror_window(values)), values)

    def test_body_only_removes_face_without_changing_body_or_mask(self):
        original = np.ones((20, FEATURES), dtype=np.float32)
        result = body_only(original)
        self.assertTrue((result[:, :10] == 0).all())
        self.assertTrue((result[:, 34:39] == 0).all())
        np.testing.assert_array_equal(result[:, 10:34], original[:, 10:34])
        np.testing.assert_array_equal(result[:, 39:], original[:, 39:])

    def features(self, count):
        values = np.zeros((count, FEATURES), dtype=np.float32)
        values[:, 55] = 1
        return values

    def test_pose_shape_is_invariant_to_image_translation_and_uniform_scale(self):
        original, _ = pose_features(prediction(), None)
        transformed, _ = pose_features(prediction(scale=3, shift=200), None)
        np.testing.assert_allclose(original, transformed, atol=1e-6)

    def test_ambiguous_people_create_missing_frame_and_reset_motion(self):
        result = prediction()
        result.boxes.xyxy = result.boxes.xyxy.repeat(2, 1)
        values, previous = pose_features(result, (np.zeros(2), 1))
        self.assertEqual(values[55], 0)
        self.assertIsNone(previous)

    def test_windows_do_not_cross_label_interval(self):
        times = np.arange(0, 6, .1)
        result = windows_for_segment(times, self.features(len(times)), 1, 3)
        self.assertTrue(result)
        for start, window in result:
            self.assertGreaterEqual(start, 1)
            self.assertLessEqual(start + 1.9, 3 + 1e-6)

    def test_missing_temporal_gap_is_not_duplicated_into_a_complete_window(self):
        times = np.concatenate((np.arange(0, .8, .1), np.arange(1.4, 2, .1)))
        self.assertFalse(windows_for_segment(times, self.features(len(times)), 0, 1.9))

    def test_low_person_coverage_rejects_window(self):
        times = np.arange(0, 2, .1)
        values = self.features(len(times))
        values[:7, 55] = 0
        self.assertFalse(windows_for_segment(times, values, 0, 1.9))


if __name__ == '__main__':
    unittest.main()
