"""Shared features and small temporal model for an exploratory RGB baseline."""

import numpy as np
import torch
from torch import nn

SAMPLE_HZ = 10
WINDOW = 20
FEATURES = 56
MIRROR_JOINTS = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def body_only(window):
    result = window.copy()
    result[..., :10] = 0
    result[..., 34:39] = 0
    return result


def mirror_window(window):
    result = window.copy()
    xy = window[..., :34].reshape(*window.shape[:-1], 17, 2)[..., MIRROR_JOINTS, :].copy()
    xy[..., 0] *= -1
    result[..., :34] = xy.reshape(*window.shape[:-1], 34)
    result[..., 34:51] = window[..., 34:51][..., MIRROR_JOINTS]
    result[..., 52] *= -1
    return result


def augment_windows(batch, rng):
    result = batch.copy()
    for index, window in enumerate(result):
        if rng.random() < .5:
            window = mirror_window(window)
        xy = window[:, :34].reshape(-1, 17, 2)
        visible = (window[:, 34:51] > 0)[..., None]
        xy += rng.normal(0, .012, size=(1, 17, 2)).astype(np.float32) * visible
        stretch = rng.uniform(.9, 1.1)
        xy[..., 0] *= stretch
        window[:, 51] += np.log(stretch) * window[:, 55]
        # A little confidence variation and one missing joint discourage memorizing
        # the exact visibility pattern of a training subject or camera angle.
        window[:, 34:51] *= rng.uniform(.75, 1, size=(1, 17))
        if rng.random() < .4:
            joint = int(rng.integers(5, 17))
            xy[:, joint] = 0
            window[:, 34 + joint] = 0
        result[index] = window
    return result


def pose_features(result, previous):
    """Accept exactly one person; ambiguous/missing frames stay explicitly masked."""
    vector = np.zeros(FEATURES, dtype=np.float32)
    if len(result.boxes) != 1 or result.keypoints is None:
        return vector, None
    confidence = result.keypoints.conf[0].cpu().numpy()
    if (confidence[[5, 6, 11, 12, 13, 14, 15, 16]] >= .5).sum() < 3:
        return vector, None
    xy = result.keypoints.xy[0].cpu().numpy()
    box = result.boxes.xyxy[0].cpu().numpy()
    width, height = np.maximum(box[2:] - box[:2], 1)
    center = (box[:2] + box[2:]) / 2
    scale = max(width, height)
    visible = confidence >= .25
    relative = np.clip((xy - center) / scale, -2, 2)
    relative[~visible] = 0
    vector[:34] = relative.reshape(-1)
    vector[34:51] = confidence * visible
    vector[51] = np.clip(np.log(width / height), -3, 3)
    if previous is not None:
        old_center, old_scale = previous
        vector[52:54] = np.clip((center - old_center) / max(old_scale, 1), -2, 2)
        vector[54] = np.clip(np.log(scale / max(old_scale, 1)), -2, 2)
    vector[55] = 1
    return vector, (center, scale)


def windows_for_segment(times, values, start, end, stride=.2, window_steps=WINDOW):
    """Use the video time grid; reject gaps and keep each window inside its label."""
    result = []
    if window_steps < 2:
        raise ValueError('A temporal window requires at least two steps')
    duration = (window_steps - 1) / SAMPLE_HZ
    for beginning in np.arange(start, end - duration + 1e-6, stride):
        targets = beginning + np.arange(window_steps) / SAMPLE_HZ
        positions = np.searchsorted(times, targets)
        right = np.clip(positions, 0, len(times) - 1)
        left = np.clip(positions - 1, 0, len(times) - 1)
        indices = np.where(abs(times[left] - targets) < abs(times[right] - targets), left, right)
        if (abs(times[indices] - targets) > .075).any():
            continue
        # Never borrow an unlabelled frame just outside the segment boundary.
        if times[indices].min() < start - 1e-6 or times[indices].max() > end + 1e-6:
            continue
        window = values[indices]
        if window[:, 55].mean() < .7:
            continue
        result.append((float(beginning), window.copy()))
    return result


class ActionNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(FEATURES, 64, 3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 64, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Dropout(.25), nn.Conv1d(64, 64, 3, padding=4, dilation=4), nn.ReLU())
        self.head = nn.Linear(64, classes)

    def forward(self, value):
        hidden = self.network(value.transpose(1, 2))
        return self.head(hidden.mean(dim=-1))
