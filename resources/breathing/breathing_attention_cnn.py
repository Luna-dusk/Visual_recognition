"""Shared Range-Profile amplitude Attention-CNN components.

This module deliberately consumes no I/Q samples, phase, displacement, RDM,
or point-cloud features.  Its input is a dynamic ``time x (target_bin +/- 3)``
Range Profile amplitude patch and its adjacent-bin background difference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_PYTHON_PACKAGES = PROJECT_ROOT / ".python_packages"
if PROJECT_PYTHON_PACKAGES.exists() and str(PROJECT_PYTHON_PACKAGES) not in sys.path:
    sys.path.insert(0, str(PROJECT_PYTHON_PACKAGES))

import torch
from torch import nn


# v2 selects the dynamic ROI inside each 64-frame model window.  This makes
# offline training, file prediction and real-time prediction causally equal:
# no first window can use frames that have not arrived yet in real time.
ATTENTION_PIPELINE_ID = "range_profile_window_local_roi_attention_cnn_v2"
ROI_RADIUS_BINS = 3
INPUT_CHANNELS = 2


def build_roi_amplitude_tensor(range_profile_window, roi_bin_track_window):
    """Create a normalized two-channel [2, time, 7] amplitude tensor.

    Channel 0 is the dynamic ROI magnitude patch.  Channel 1 is the same
    patch after subtracting the adjacent-bin local background for each frame.
    Normalization is per window, so radar gain is not a learned shortcut.
    """
    profiles = np.asarray(range_profile_window, dtype=np.float32)
    track = np.asarray(roi_bin_track_window, dtype=np.int32).reshape(-1)
    if profiles.ndim != 2 or len(profiles) != len(track) or len(track) < 8:
        return None

    radius = ROI_RADIUS_BINS
    patches, backgrounds = [], []
    for profile, target_bin in zip(profiles, track):
        target_bin = int(np.clip(target_bin, 0, profile.size - 1))
        roi_indices = np.clip(
            np.arange(target_bin - radius, target_bin + radius + 1),
            0,
            profile.size - 1,
        )
        bg_indices = np.clip(
            np.concatenate((
                np.arange(target_bin - 6, target_bin - radius),
                np.arange(target_bin + radius + 1, target_bin + 7),
            )),
            0,
            profile.size - 1,
        )
        patches.append(profile[roi_indices])
        backgrounds.append(float(np.mean(profile[bg_indices])))

    patch = np.asarray(patches, dtype=np.float32)
    background = np.asarray(backgrounds, dtype=np.float32)[:, None]
    residual = patch - background

    def normalize(channel):
        centre = float(np.median(channel))
        scale = float(np.std(channel))
        return (channel - centre) / max(scale, 1e-6)

    tensor = np.stack((normalize(patch), normalize(residual)), axis=0)
    return np.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class SpatialAttention(nn.Module):
    """Lightweight spatial gate over ROI time-bin feature maps."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        summary = torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1)
        return x * torch.sigmoid(self.gate(summary))


class TemporalAttention(nn.Module):
    """Weight informative frames without changing the 64-frame input length."""

    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 2)
        self.score = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )

    def forward(self, x):
        # x: [batch, channels, time]
        weights = torch.softmax(self.score(x), dim=-1)
        pooled = torch.sum(x * weights, dim=-1)
        return pooled, weights.squeeze(1)


class BreathingAttentionCNN(nn.Module):
    """Small CNN for a 64x7 Range Profile amplitude ROI."""

    def __init__(self, dropout=0.25):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS, 16, kernel_size=(5, 3), padding=(2, 1), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=(5, 3), padding=(2, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(32, 48, kernel_size=(3, 3), padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.spatial_attention = SpatialAttention()
        self.temporal_attention = TemporalAttention(48)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(48, 24),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(24, 1),
        )

    def forward(self, x, return_attention=False):
        feature_map = self.spatial_attention(self.encoder(x))
        temporal_features = feature_map.mean(dim=3)
        pooled, temporal_weights = self.temporal_attention(temporal_features)
        logits = self.classifier(pooled).squeeze(1)
        if return_attention:
            return logits, temporal_weights
        return logits
