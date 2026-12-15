"""Shared, timestamp-based preprocessing for newly trained motion models."""
from collections import deque
import math

import numpy as np

from resources.motion.feature_utils import (
    extract_window_features, get_all_feature_names, is_plausible_frame,
)

PIPELINE_ID = "recording_timestamp_windows_v1"
WINDOW_SECONDS = 1.0
STEP_SECONDS = 0.1
SEQUENCE_LENGTH = 25
MIN_FRAMES = 5
MAX_FRAME_GAP = 0.5


class MotionSequenceBuilder:
    """Process complete [end-1, end) windows on a fixed capture-time grid.

    The first window ends one second after the first valid frame. Incomplete
    windows and capture gaps clear sequence history, rather than bridging data.
    update() returns every ready sequence; a live caller may use the latest.
    """

    def __init__(self):
        self.feature_names = get_all_feature_names()
        self.reset()

    def reset(self):
        self.frames = deque()
        self.history = deque(maxlen=SEQUENCE_LENGTH)
        self.origin = None
        self.index = 0
        self.last_timestamp = None

    def update(self, frame):
        timestamp = float(frame["timestamp"])
        if not math.isfinite(timestamp):
            raise ValueError("Nonfinite capture timestamp")
        if self.last_timestamp is not None:
            if timestamp < self.last_timestamp:
                raise ValueError("Capture timestamps moved backwards")
            if timestamp - self.last_timestamp > MAX_FRAME_GAP:
                self.reset()
        self.last_timestamp = timestamp
        if is_plausible_frame(frame):
            self.frames.append(dict(frame))
            if self.origin is None:
                self.origin = timestamp
        if self.origin is None:
            return []
        outputs = []
        while True:
            end = self.origin + WINDOW_SECONDS + self.index * STEP_SECONDS
            if end > timestamp + 1e-7:
                break
            start = end - WINDOW_SECONDS
            self.index += 1
            while self.frames and self.frames[0]["timestamp"] < start:
                self.frames.popleft()
            window = [f for f in self.frames if start <= f["timestamp"] < end]
            if len(window) < MIN_FRAMES:
                self.history.clear()
                continue
            features = extract_window_features(window)
            vector = [features[name] for name in self.feature_names]
            if not np.isfinite(vector).all():
                raise ValueError("Nonfinite window features")
            self.history.append((start, end, vector))
            if len(self.history) == SEQUENCE_LENGTH:
                outputs.append({
                    "input": np.asarray([item[2] for item in self.history], np.float32),
                    "start": self.history[0][0], "end": end,
                    "motion_strength": sum(f["motion_score"] for f in window) / len(window),
                    "velocity_y_mean": sum(f.get("velocity_y_mean", 0.0) for f in window) / len(window),
                    "distance_mean": sum(f["distance_mean"] for f in window) / len(window),
                })
        return outputs
