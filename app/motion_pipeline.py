"""Versioned motion preprocessing with fresh-frame temporal confirmation."""

from __future__ import annotations

import collections
import math
import time
from typing import Any

import numpy as np

from app.fall_confirmation import FallConfirmation


WINDOW_DURATION = 1.0
WINDOW_STEP = 0.05
SEQUENCE_LENGTH = 25
MIN_WINDOW_FRAMES = 3


def extract_per_frame(points: list[dict[str, float]], timestamp: float) -> dict[str, float]:
    """Same per-frame statistics used by the original realtime_detect.py."""
    if not points:
        return {
            "motion_score": 0.0, "velocity_mean": 0.0, "velocity_p90": 0.0,
            "num_points": 0, "y_mean": 0.0, "y_range": 0.0,
            "distance_mean": 0.0, "x_mean": 0.0,
            "velocity_y_mean": 0.0, "velocity_y_p90": 0.0,
            "timestamp": timestamp,
        }
    radial = [float(point["velocity"]) for point in points]
    # Doppler velocity is radial, not vertical. Only explicitly supplied,
    # gravity-aligned velocity may drive stand-up/upward suppression.
    vertical_available = all("vertical_velocity" in point for point in points)
    vertical = [float(point["vertical_velocity"]) for point in points] if vertical_available else [0.0] * len(points)
    absolute = [abs(value) for value in radial]
    y_values = [float(point["y"]) for point in points]
    distances = [math.hypot(float(point["x"]), float(point["y"])) for point in points]
    index = max(0, math.ceil(0.90 * len(points)) - 1)
    return {
        "motion_score": sum(absolute),
        "velocity_mean": sum(absolute) / len(absolute),
        "velocity_p90": sorted(absolute)[index],
        "num_points": len(points),
        "y_mean": sum(y_values) / len(y_values),
        "y_range": max(y_values) - min(y_values),
        "distance_mean": sum(distances) / len(distances),
        "x_mean": sum(float(point["x"]) for point in points) / len(points),
        "velocity_y_mean": sum(vertical) / len(vertical),
        "velocity_y_p90": sorted(vertical)[index],
        "radial_velocity_mean": sum(radial) / len(radial),
        "vertical_velocity_available": vertical_available,
        "timestamp": timestamp,
    }


class MotionRealtimePipeline:
    """Use legacy or manifest-selected sampling and confirm fresh observations."""

    def __init__(self, manager) -> None:
        from resources.motion.feature_utils import (
            extract_window_features,
            get_all_feature_names,
            is_plausible_frame,
        )

        self.manager = manager
        self.extract_window_features = extract_window_features
        self.is_plausible_frame = is_plausible_frame
        self.feature_names = tuple(get_all_feature_names())
        self.shared_preprocessing = bool(getattr(getattr(manager, "motion_detector", None), "metadata", {}).get("pipeline_version"))
        self.confirmer = FallConfirmation()
        self.reset()

    def reset(self) -> None:
        from resources.motion.preprocessing import MotionSequenceBuilder
        self.sequence_builder = MotionSequenceBuilder()
        self.pending_sample = None
        self.last_prime_index = 0
        self.frames: collections.deque[dict[str, float]] = collections.deque()
        self.window_history: collections.deque[dict[str, float]] = collections.deque(maxlen=SEQUENCE_LENGTH * 2)
        self.last_tick: float | None = None
        self.last_feature_timestamp: float | None = None
        self.last_ingest_timestamp: float | None = None
        self.confirmer.reset()

    def ingest(self, points: list[dict[str, float]], timestamp: float) -> None:
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("Capture timestamp must be finite")
        if self.last_ingest_timestamp is not None:
            if timestamp < self.last_ingest_timestamp:
                raise ValueError("Capture timestamps moved backwards")
            if timestamp - self.last_ingest_timestamp > 0.5:
                self.reset()
        self.last_ingest_timestamp = timestamp
        frame = extract_per_frame(points, timestamp)
        if self.shared_preprocessing:
            samples = self.sequence_builder.update(frame)
            if self.pending_sample is not None and timestamp - self.pending_sample["end"] > 0.5:
                self.pending_sample = None
            if samples:
                self.pending_sample = samples[-1]
            elif self.sequence_builder.history and len(self.sequence_builder.history) < SEQUENCE_LENGTH:
                # Populate motion-spike context during model warm-up, as the
                # legacy path does. Advance once per capture-time window.
                if self.last_prime_index != self.sequence_builder.index:
                    end = self.sequence_builder.history[-1][1]
                    window = [f for f in self.sequence_builder.frames if end - 1.0 <= f["timestamp"] < end]
                    if window:
                        self.confirmer.update("unknown", 0.0,
                                              sum(f["motion_score"] for f in window) / len(window),
                                              sum(f.get("velocity_y_mean", 0.0) for f in window) / len(window),
                                              timestamp=end)
            self.last_prime_index = self.sequence_builder.index
            return
        # Match the original realtime_detect.py: only plausible point-cloud
        # frames enter the rolling motion window and TCN-LSTM sequence.
        if not self.is_plausible_frame(frame):
            return
        self.frames.append(frame)
        cutoff = timestamp - 5.0
        while self.frames and self.frames[0]["timestamp"] < cutoff:
            self.frames.popleft()

    def tick(self, now: float | None = None) -> tuple[dict[str, float], dict[str, Any], dict[str, float]] | None:
        now = time.monotonic() if now is None else float(now)
        if self.shared_preprocessing:
            sample, self.pending_sample = self.pending_sample, None
            if sample is None:
                return None
            raw_result = self.manager.predict("motion", sample["input"])
            label = max(("walk", "sit", "fall", "normal"), key=lambda key: raw_result[key])
            confirmation = self.confirmer.update(label, raw_result[label],
                                                 sample["motion_strength"], sample["velocity_y_mean"], timestamp=sample["end"])
            diagnostics = {key: sample[key] for key in
                           ("motion_strength", "velocity_y_mean", "distance_mean")}
            diagnostics["evidence_timestamp"] = sample["end"]
            return raw_result, confirmation, diagnostics
        if self.last_tick is not None and now - self.last_tick < WINDOW_STEP:
            return None
        # Keep the legacy scheduling interval, but never append a duplicate
        # feature window when no newer captured data is available.
        try:
            if not self.frames:
                return None
            # Same anchor as the original FrameBuffer: newest received radar frame.
            newest_timestamp = self.frames[-1]["timestamp"]
            if self.last_feature_timestamp is not None and newest_timestamp <= self.last_feature_timestamp:
                return None
            window = [frame for frame in self.frames if frame["timestamp"] >= newest_timestamp - WINDOW_DURATION]
            if len(window) < MIN_WINDOW_FRAMES:
                return None

            motion_strength = sum(frame["motion_score"] for frame in window) / len(window)
            velocity_y_mean = sum(frame["velocity_y_mean"] for frame in window) / len(window)
            features = self.extract_window_features(window)
            self.window_history.append(features)
            self.last_feature_timestamp = newest_timestamp
            # The original GUI updates FallStateMachine at every 50-ms tick,
            # including its 25-window warm-up period (with an ``unknown`` model
            # result).  Keeping these entries is essential: the confirmation
            # policy requires ten recent motion records for its 2-s spike check.
            if len(self.window_history) < SEQUENCE_LENGTH:
                self.confirmer.update("unknown", 0.0, motion_strength, velocity_y_mean, timestamp=newest_timestamp)
                return None

            model_input = np.asarray(
                [[item[name] for name in self.feature_names] for item in list(self.window_history)[-SEQUENCE_LENGTH:]],
                dtype=np.float32,
            )
            raw_result = self.manager.predict("motion", model_input)
            label = max(("walk", "sit", "fall", "normal"), key=lambda key: raw_result[key])
            confirmation = self.confirmer.update(
                label,
                raw_result[label],
                motion_strength,
                velocity_y_mean,
                timestamp=newest_timestamp,
            )
            return raw_result, confirmation, {
                "motion_strength": motion_strength,
                "velocity_y_mean": velocity_y_mean,
                "distance_mean": sum(frame["distance_mean"] for frame in window) / len(window),
                "evidence_timestamp": newest_timestamp,
            }
        finally:
            self.last_tick = now
