"""Mode switching that preserves the original normal/still motion policy."""

from __future__ import annotations

from enum import Enum
import math
from typing import Any


class DetectionMode(str, Enum):
    MOTION = "motion"
    BREATHING = "breathing"


class DetectionStateMachine:
    """Enter breathing mode only after confirmed normal/still motion state."""

    def __init__(
        self,
        stillness_seconds: float = 30.0,
        breathing_absence_seconds: float = 10.0,
        breathing_threshold: float = 0.40,
    ) -> None:
        if stillness_seconds <= 0 or breathing_absence_seconds <= 0:
            raise ValueError("timing values must be greater than zero")
        if not 0.0 <= breathing_threshold <= 1.0:
            raise ValueError("breathing_threshold must be between zero and one")
        self.stillness_seconds = float(stillness_seconds)
        self.breathing_absence_seconds = float(breathing_absence_seconds)
        self.breathing_threshold = float(breathing_threshold)
        self.reset()

    def reset(self) -> dict[str, Any]:
        self.mode = DetectionMode.MOTION
        self._still_since: float | None = None
        self._no_breathing_since: float | None = None
        self.last_motion_result: dict[str, float] | None = None
        self.last_breathing_result: dict[str, float] | None = None
        self._last_motion_timestamp: float | None = None
        return self.status("reset")

    def update_motion(
        self,
        motion_result: dict[str, float],
        still_candidate: bool,
        timestamp: float,
        fall_confirmed: bool = False,
    ) -> dict[str, Any]:
        now = float(timestamp)
        if not math.isfinite(now):
            raise ValueError("Motion timestamp must be finite")
        if self.mode is DetectionMode.BREATHING:
            return self.status("ignored_motion_result")
        if self._last_motion_timestamp is not None:
            if now <= self._last_motion_timestamp:
                return self.status("ignored_stale_motion_result")
            if now - self._last_motion_timestamp > 0.5:
                self._still_since = None
        self._last_motion_timestamp = now
        self.last_motion_result = dict(motion_result)
        if fall_confirmed:
            self._still_since = None
            return self.status("confirmed_fall")
        if not still_candidate:
            self._still_since = None
            return self.status("motion_detected")
        if self._still_since is None:
            self._still_since = now
            return self.status("stillness_started")
        if now - self._still_since >= self.stillness_seconds:
            self.mode = DetectionMode.BREATHING
            return self.status("entered_breathing_mode")
        return self.status("stillness_continues")

    def update_breathing(self, breathing_result: dict[str, float], timestamp: float) -> dict[str, Any]:
        if "breathing_probability" not in breathing_result:
            raise KeyError("breathing_result must include breathing_probability")
        self.last_breathing_result = dict(breathing_result)
        if self.mode is not DetectionMode.BREATHING:
            return self.status("ignored_breathing_result")
        probability = float(breathing_result["breathing_probability"])
        now = float(timestamp)
        if probability >= self.breathing_threshold:
            self._no_breathing_since = None
            return self.status("breathing_detected")
        if self._no_breathing_since is None:
            self._no_breathing_since = now
            return self.status("no_breathing_started")
        if now - self._no_breathing_since < self.breathing_absence_seconds:
            return self.status("no_breathing_continues")
        self.mode = DetectionMode.MOTION
        self._still_since = None
        self._no_breathing_since = None
        return self.status("breathing_absent_timeout")

    def no_breathing_elapsed(self, timestamp: float) -> float | None:
        """Elapsed absence time for display only; it does not alter decisions."""
        if self._no_breathing_since is None:
            return None
        return max(0.0, float(timestamp) - self._no_breathing_since)

    def status(self, transition: str | None = None) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "transition": transition,
            "stillness_required_seconds": self.stillness_seconds,
            "breathing_absence_seconds": self.breathing_absence_seconds,
            "last_motion_result": self.last_motion_result,
            "last_breathing_result": self.last_breathing_result,
        }
