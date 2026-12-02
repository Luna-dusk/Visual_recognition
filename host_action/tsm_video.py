"""Eight-frame TSM transfer model using the official MIT Kinetics-400 weights.

TemporalShift follows MIT HAN Lab's implementation (MIT license in
third_party/TSM_LICENSE). Inputs use the existing RGB cache preprocessing;
normalization is applied here, identically during training and streaming.
"""
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet50

from rgb_video_pipeline import LABELS, STEPS, BASE

PRETRAINED = BASE / 'weights/TSM_kinetics_RGB_resnet50_shift8_blockres_avg_segment8_e50.pth'
ARCHITECTURE = 'tsm_resnet50_8f'


class TemporalShift(nn.Module):
    def __init__(self, net, steps=STEPS):
        super().__init__()
        self.net, self.steps = net, steps

    def forward(self, value):
        nt, channels, height, width = value.shape
        if nt % self.steps:
            raise ValueError('Incomplete TSM clip')
        sequence = value.reshape(-1, self.steps, channels, height, width)
        fold = channels // 8
        shifted = torch.zeros_like(sequence)
        shifted[:, :-1, :fold] = sequence[:, 1:, :fold]
        shifted[:, 1:, fold:2 * fold] = sequence[:, :-1, fold:2 * fold]
        shifted[:, :, 2 * fold:] = sequence[:, :, 2 * fold:]
        return self.net(shifted.reshape(nt, channels, height, width))


class TSMVideoNet(nn.Module):
    feature_size = 2048 * 3

    def __init__(self, finetune=False, pretrained=False):
        super().__init__()
        self.backbone = resnet50(weights=None)
        for name in ['layer1', 'layer2', 'layer3', 'layer4']:
            for block in getattr(self.backbone, name):
                block.conv1 = TemporalShift(block.conv1)
        self.backbone.fc = nn.Identity()
        if pretrained:
            checkpoint = torch.load(PRETRAINED, map_location='cpu', weights_only=True)
            original = checkpoint['state_dict']
            state = {}
            unused = []
            for name, value in original.items():
                name = name.removeprefix('module.')
                if name.startswith('base_model.'):
                    state[name.removeprefix('base_model.')] = value
                else:
                    unused.append(name)
            if set(unused) != {'new_fc.weight', 'new_fc.bias'}:
                raise ValueError('Unexpected publisher checkpoint tensors: ' + str(unused))
            self.backbone.load_state_dict(state, strict=True)
        self.classifier = nn.Sequential(nn.LayerNorm(self.feature_size), nn.Dropout(.4),
            nn.Linear(self.feature_size, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, len(LABELS)))
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, None, :, None, None], persistent=False)
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, None, :, None, None], persistent=False)
        self.finetune = finetune
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        if finetune:
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad_(True)
            for module in self.backbone.modules():
                if isinstance(module, nn.BatchNorm2d):
                    for parameter in module.parameters():
                        parameter.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self, value):
        if value.ndim != 5 or value.shape[1:3] != (STEPS, 3):
            raise ValueError('Expected B x 8 x 3 x H x W RGB clips')
        batch = value.shape[0]
        value = (value - self.mean) / self.std
        features = self.backbone(value.flatten(0, 1)).reshape(batch, STEPS, 2048)
        return torch.cat([features.mean(1), features.amax(1), features.diff(dim=1).abs().mean(1)], 1)

    def forward(self, value):
        return self.classifier(value if value.ndim == 2 else self.features(value))


def load_video_model(path, device):
    """Load a local trained model without fetching or requiring pretrained weights."""
    checkpoint = torch.load(Path(path), map_location='cpu', weights_only=True)
    from rgb_video_pipeline import HZ, SIZE, VideoNet
    if (checkpoint['labels'] != LABELS or checkpoint['steps'] != STEPS or
            checkpoint['sample_hz'] != HZ or checkpoint['size'] != SIZE):
        raise ValueError('Checkpoint and stream preprocessing disagree')
    architecture = checkpoint.get('architecture', 'yolo_gru')
    if architecture not in {ARCHITECTURE, 'yolo_gru'}:
        raise ValueError('Unknown video architecture: ' + architecture)
    model = TSMVideoNet(checkpoint['finetune']) if architecture == ARCHITECTURE else VideoNet(checkpoint['finetune'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.to(device).eval(), checkpoint
