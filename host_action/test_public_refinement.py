"""Guard frozen encoders, inference consistency and strict continuation gates."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import public_refinement as fusion
from rgb_video_pipeline import TARGETS, LABELS
from run_public_refinement import target_shortfalls, validation_key


class FakeImageBackbone(nn.Module):
    def forward(self, value):
        return value.mean((1, 2, 3))[:, None].expand(-1, 1280)


class FakeGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = FakeImageBackbone()
        self.project = nn.Sequential(nn.Linear(1280, 192), nn.Dropout(.5))
        self.temporal = nn.GRU(192, 128, batch_first=True)


class FakeTSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(3, 6144)

    def features(self, value):
        return self.project(value.mean((1, 3, 4)))


class RefinementTests(unittest.TestCase):
    def references(self, folder):
        result = {}
        for name in ['gru', 'tsm']:
            path = Path(folder) / (name + '.pt')
            path.write_text('fake encoder for wiring regression only')
            result[name] = {'path': str(path), 'sha256': fusion.file_sha(path)}
        return result

    def fake_loader(self, path, device):
        if Path(path).stem == 'gru':
            return FakeGRU(), {'architecture': 'yolo_gru'}
        return FakeTSM(), {'architecture': 'tsm_resnet50_8f'}

    def test_frozen_features_match_direct_inference_and_do_not_train_encoders(self):
        torch.set_num_threads(2)
        for kind in ['linear', 'mlp']:
            with tempfile.TemporaryDirectory() as folder, patch.object(fusion, 'load_video_model', self.fake_loader):
                model = fusion.RefinedVideoNet(self.references(folder), kind).eval()
                inputs = torch.rand(2, 8, 3, 8, 8)
                with torch.no_grad():
                    cached = model.encoders(inputs)
                    self.assertEqual(tuple(cached.shape), (2, fusion.FEATURES))
                    self.assertTrue(torch.allclose(model(inputs), model(cached), atol=1e-6))
                model.train()
                self.assertFalse(model.encoders.training)
                self.assertFalse(model.encoders.gru.project.training)
                model(cached.detach()).square().mean().backward()
                self.assertTrue(any(p.grad is not None for p in model.head.parameters()))
                self.assertTrue(all(p.grad is None for p in model.encoders.parameters()))

    def test_changed_encoder_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            references = self.references(folder)
            Path(references['gru']['path']).write_text('changed')
            with self.assertRaisesRegex(ValueError, 'weights changed'):
                fusion.FrozenEncoders(references)

    def test_unknown_head_fails_instead_of_silent_model_change(self):
        with self.assertRaises(ValueError):
            fusion.build_head('unknown')

    def test_continuation_requires_overall_and_every_class(self):
        policy = {'targets': TARGETS, 'overall_accuracy_min': .95, 'per_target_recall_min': .9}
        report = {'target_accuracy_including_unknown': .95,
                  'per_class': {name: {'support': 100, 'recall': .9} for name in TARGETS}}
        self.assertEqual(target_shortfalls(report, policy), [])
        report['per_class']['curled_up']['recall'] = .89
        self.assertEqual(target_shortfalls(report, policy)[0]['label'], 'curled_up')
        report['per_class']['curled_up'] = {'support': 0, 'recall': None}
        self.assertTrue(target_shortfalls(report, policy))
        report['target_accuracy_including_unknown'] = .94
        self.assertEqual(target_shortfalls(report, policy)[0]['metric'], 'overall_accuracy')

    def test_nonfinite_metrics_cannot_stop_continuation_as_passed(self):
        policy = {'targets': TARGETS, 'overall_accuracy_min': .95, 'per_target_recall_min': .9}
        report = {'target_accuracy_including_unknown': float('nan'),
                  'per_class': {name: {'support': 100, 'recall': float('nan')} for name in TARGETS}}
        self.assertEqual(len(target_shortfalls(report, policy)), 1 + len(TARGETS))

    def test_supported_validation_recall_constraint_outweighs_high_accuracy(self):
        policy = {'targets': TARGETS, 'overall_accuracy_min': .95, 'per_target_recall_min': .9}
        balanced = {'target_accuracy_including_unknown': .95,
                    'per_class': {name: {'support': 100, 'recall': .9} for name in TARGETS}}
        weak = {'target_accuracy_including_unknown': .99,
                'per_class': {name: {'support': 100, 'recall': .99} for name in TARGETS}}
        weak['per_class']['prone']['recall'] = .89
        self.assertGreater(validation_key(balanced, policy), validation_key(weak, policy))
        balanced['per_class']['curled_up'] = {'support': 0, 'recall': None}
        self.assertTrue(target_shortfalls(balanced, policy))


if __name__ == '__main__':
    unittest.main()
