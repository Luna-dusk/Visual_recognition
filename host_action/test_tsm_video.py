"""Ensure temporal shifts never mix distinct clips and trained features agree."""
import unittest

import torch
from torch import nn

from tsm_video import TemporalShift, TSMVideoNet, PRETRAINED


class TransferTests(unittest.TestCase):
    def test_temporal_shift_has_zero_boundary_between_people_clips(self):
        value = torch.ones(16, 8, 1, 1)
        value[8:] *= 100
        result = TemporalShift(nn.Identity())(value)
        self.assertEqual(float(result[7, 0]), 0.)
        self.assertEqual(float(result[8, 1]), 0.)
        self.assertEqual(float(result[6, 0]), 1.)
        self.assertEqual(float(result[9, 1]), 100.)

    @unittest.skipUnless(PRETRAINED.exists(), 'Official weights have not been downloaded')
    def test_official_weights_and_cached_feature_training(self):
        torch.set_num_threads(2)
        model = TSMVideoNet(pretrained=True).eval()
        with torch.no_grad():
            value = torch.rand(1, 8, 3, 64, 64)
            features = model.features(value)
            logits = model(value)
            self.assertTrue(torch.allclose(logits, model(features), atol=1e-6))
            self.assertTrue(torch.isfinite(logits).all())
        model.train()
        model(features.detach()).sum().backward()
        self.assertIsNotNone(model.classifier[-1].weight.grad)
        self.assertTrue(torch.isfinite(model.classifier[-1].weight.grad).all())
        self.assertFalse(model.backbone.bn1.training)
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))


if __name__ == '__main__':
    unittest.main()
