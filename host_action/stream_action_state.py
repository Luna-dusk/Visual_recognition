"""Causal stream state, kept separate from neural models for regression checks."""
from collections import deque

import numpy as np


class RGBHistory:
    def __init__(self, steps=8, hz=6., tolerance=.075):
        self.steps, self.hz, self.tolerance = steps, hz, tolerance
        self.items = deque(maxlen=64)

    def append(self, timestamp, frame, track_ids):
        if self.items and (timestamp <= self.items[-1][0] or timestamp - self.items[-1][0] > .5):
            self.items.clear()
        self.items.append((float(timestamp), frame, frozenset(track_ids)))

    def window(self):
        if len(self.items) < self.steps:
            return None
        times = np.array([item[0] for item in self.items])
        targets = times[-1] - np.arange(self.steps - 1, -1, -1) / self.hz
        indices = abs(times[:, None] - targets).argmin(0)
        if len(set(indices)) != self.steps or (abs(times[indices] - targets) > self.tolerance).any():
            return None
        chosen = [self.items[index] for index in indices]
        identities = [item[2] for item in chosen]
        same_person = next(iter(identities[0])) if (
            len(identities[0]) == 1 and all(ids == identities[0] for ids in identities)) else None
        return {'frames': np.stack([item[1] for item in chosen]),
                'start_s': float(times[indices[0]]), 'end_s': float(times[indices[-1]]),
                'consistent_track_id': same_person}


class DecisionFilter:
    """Optional confirmation never repeats a stale action on missing evidence."""
    def __init__(self, threshold=.7, confirmations=2):
        if not 0 <= threshold <= 1 or confirmations < 1:
            raise ValueError('Invalid decision policy')
        self.threshold, self.confirmations = threshold, confirmations
        self.label, self.count = None, 0

    def update(self, label=None, score=None):
        if label is None or score is None or not np.isfinite(score) or score < self.threshold:
            self.label, self.count = None, 0
            return 'unknown_low_confidence' if label is not None else 'unknown_missing'
        self.count = self.count + 1 if label == self.label else 1
        self.label = label
        # Preserve brief fall evidence. This is an experimental display policy,
        # not a calibrated alarm or proof that a fall occurred.
        required = 1 if label == 'fall_event' else self.confirmations
        return label if self.count >= required else 'unknown_unconfirmed'


class TrackHistory:
    def __init__(self, steps=20, max_gap=.3):
        self.times = deque(maxlen=steps + 5)
        self.features = deque(maxlen=steps + 5)
        self.previous = None
        self.max_gap = max_gap

    def prepare(self, timestamp):
        if self.times and (timestamp <= self.times[-1] or timestamp - self.times[-1] > self.max_gap):
            self.times.clear()
            self.features.clear()
            self.previous = None

    def append(self, timestamp, feature, previous):
        self.times.append(timestamp)
        self.features.append(feature)
        self.previous = previous
