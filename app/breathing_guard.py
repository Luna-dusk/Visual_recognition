"""Deployment-side guard for false breathing positives in empty rooms."""

from __future__ import annotations

from collections import deque
from typing import Any


class BreathingDecisionGuard:
    """Require repeated Attention-CNN evidence without changing its input policy.

    The Attention-CNN probability, 0.40 threshold and median smoothing remain
    unchanged.  Original ROI diagnostics are retained for logging, but are
    not hard vetoes: weak real breathing can have a low ROI presence score.
    """

    WINDOW_SIZE = 5
    REQUIRED_POSITIVES = 3
    THRESHOLD = 0.40

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._history: deque[bool] = deque(maxlen=self.WINDOW_SIZE)

    def update(self, probability: float, target_info: dict[str, Any] | None) -> dict[str, Any]:
        info = target_info or {}
        roi_valid = bool(info.get("human_detected", False))
        periodicity = float(info.get("roi_amplitude_periodicity_score", 0.0))
        # A 64-frame / 5-Hz window can contain only one weak breathing cycle.
        # Keep periodicity as a diagnostic rather than a hard veto, otherwise
        # real shallow breathing is rejected before CNN confirmation.
        periodic = periodicity > 0.0
        candidate = float(probability) >= self.THRESHOLD
        self._history.append(candidate)
        positives = sum(self._history)
        confirmed = positives >= self.REQUIRED_POSITIVES
        return {
            "confirmed": confirmed,
            "roi_valid": roi_valid,
            "periodic": periodic,
            "periodicity_score": periodicity,
            "candidate": candidate,
            "positive_count": positives,
            "required_count": self.REQUIRED_POSITIVES,
            "human_presence_score": float(info.get("human_presence_score", 0.0)),
        }
