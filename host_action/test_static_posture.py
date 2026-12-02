"""Checks that static training and real inference use the same pose geometry."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from action_baseline import pose_features
from static_posture import (StaticPostureNet, augment_static, features_from_person,
                            load_posture_model, static_features)


class StaticPostureTests(unittest.TestCase):
    def test_training_landmarks_match_existing_inference_geometry(self):
        xy = np.arange(34, dtype=np.float32).reshape(17, 2) * 4 + 10
        conf = np.linspace(.1, .95, 17, dtype=np.float32)
        bbox = np.array([3, 5, 200, 250], dtype=np.float32)
        class Boxes:
            xyxy = torch.tensor(bbox)[None]
            def __len__(self):
                return 1
        result = SimpleNamespace(boxes=Boxes(), keypoints=SimpleNamespace(
            xy=torch.tensor(xy)[None], conf=torch.tensor(conf)[None]))
        frame, _ = pose_features(result, None)
        direct = features_from_person({'keypoints_xy': xy, 'keypoints_confidence': conf,
                                       'bbox_xyxy': bbox})
        np.testing.assert_allclose(direct, static_features(frame), atol=1e-7)

    def test_motion_and_face_cannot_leak_into_static_features(self):
        first = np.zeros(56, np.float32)
        second = first.copy()
        second[:10] = 10
        second[34:39] = 1
        second[52:] = 20
        np.testing.assert_array_equal(static_features(first), static_features(second))
        self.assertEqual(second[0], 10)  # Input is not modified.

    def test_insufficient_body_coverage_is_rejected(self):
        person = {'keypoints_xy': np.ones((17, 2)),
                  'keypoints_confidence': np.zeros(17), 'bbox_xyxy': [0, 0, 100, 100]}
        self.assertIsNone(features_from_person(person))

    def test_augmentation_keeps_face_removed_and_values_finite(self):
        values = static_features(np.ones((8, 56), np.float32))
        result = augment_static(values, np.random.default_rng(42))
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue((result[:, :10] == 0).all())
        self.assertTrue((result[:, 34:39] == 0).all())

    def test_temporal_checkpoints_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'wrong.pt'
            torch.save({'task': 'temporal_action'}, path)
            with self.assertRaises(ValueError):
                load_posture_model(path)

    def test_checkpoint_round_trip(self):
        model = StaticPostureNet().eval()
        features = torch.zeros((1, 52))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'static.pt'
            torch.save({'task': 'static_posture', 'feature_dim': 52,
                        'labels': ['bending','curled_up','prone','sitting','squatting','standing'],
                        'model_state': model.state_dict()}, path)
            restored, _ = load_posture_model(path)
            torch.testing.assert_close(restored(features), model(features))

    def test_synthetic_batch_has_no_single_label_video_majority(self):
        from train_static_posture import evaluate
        rows = [{'id': 'a', 'group': 'synthetic_batch', 'kind': 'synthetic_image',
                 'label': 'standing', 'feature': np.zeros(52, np.float32)},
                {'id': 'b', 'group': 'synthetic_batch', 'kind': 'synthetic_image',
                 'label': 'sitting', 'feature': np.zeros(52, np.float32)}]
        report = evaluate(StaticPostureNet().eval(), rows, 'cpu', .7)
        self.assertEqual(report['samples'], 2)
        self.assertEqual(report['groups'], [])


if __name__ == '__main__':
    unittest.main()
