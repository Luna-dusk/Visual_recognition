"""Frozen GRU/TSM feature fusion; encoders keep their original preprocessing."""
import hashlib
from pathlib import Path

import torch
from torch import nn

from rgb_video_pipeline import LABELS, STEPS, HZ, SIZE
from tsm_video import load_video_model

ARCHITECTURE = 'rgb_tsm_feature_head'
FEATURES = 6144 + 448


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_head(kind):
    if kind == 'linear':
        return nn.Sequential(nn.LayerNorm(FEATURES), nn.Dropout(.3), nn.Linear(FEATURES, len(LABELS)))
    if kind == 'mlp':
        return nn.Sequential(nn.LayerNorm(FEATURES), nn.Dropout(.35), nn.Linear(FEATURES, 128),
                             nn.GELU(), nn.Dropout(.25), nn.Linear(128, len(LABELS)))
    raise ValueError('Unknown refinement head: ' + kind)


class FrozenEncoders(nn.Module):
    def __init__(self, references):
        super().__init__()
        for name in ['gru', 'tsm']:
            record = references[name]
            if file_sha(record['path']) != record['sha256']:
                raise ValueError('Referenced encoder weights changed: ' + name)
            model, checkpoint = load_video_model(record['path'], 'cpu')
            actual = checkpoint.get('architecture', 'yolo_gru')
            expected = 'yolo_gru' if name == 'gru' else 'tsm_resnet50_8f'
            if actual != expected:
                raise ValueError('Wrong encoder architecture: ' + name)
            setattr(self, name, model.eval())
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, value):
        batch, steps = value.shape[:2]
        image_features = self.gru.backbone(value.flatten(0, 1)).reshape(batch, steps, 1280)
        projected = self.gru.project(image_features)
        temporal, _ = self.gru.temporal(projected)
        gru = torch.cat([temporal.mean(1), temporal.amax(1), projected.diff(dim=1).abs().mean(1)], 1)
        return torch.cat([self.tsm.features(value), gru], 1)


class RefinedVideoNet(nn.Module):
    def __init__(self, references, kind):
        super().__init__()
        self.encoders = FrozenEncoders(references)
        self.head = build_head(kind)

    def train(self, mode=True):
        super().train(mode)
        self.encoders.eval()
        return self

    def forward(self, value):
        return self.head(value if value.ndim == 2 else self.encoders(value))


def load_any_video_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('architecture') != ARCHITECTURE:
        del checkpoint
        return load_video_model(path, device)
    if (checkpoint['labels'] != LABELS or checkpoint['steps'] != STEPS or
            checkpoint['sample_hz'] != HZ or checkpoint['size'] != SIZE):
        raise ValueError('Refinement checkpoint preprocessing mismatch')
    model = RefinedVideoNet(checkpoint['encoders'], checkpoint['head_kind'])
    model.head.load_state_dict(checkpoint['head_state_dict'], strict=True)
    return model.to(device).eval(), checkpoint
