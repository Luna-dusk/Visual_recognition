"""Mode-aware dispatcher for the two existing model wrappers.

This module deliberately has no radar, GUI, feature-building or state-machine
logic.  Its only responsibility is selecting and invoking one detector based
on the current mode.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.breathing_detector import BreathingDetector
from app.motion_detector import MotionDetector


class InferenceManager:
    """Lazily load and call exactly one detector for each prediction request.

    ``predict`` accepts either a mode string (``motion``, ``motion_mode``,
    ``breathing`` or ``breathing_mode``), a state-machine status dictionary,
    or an object exposing a ``mode`` attribute such as
    ``DetectionStateMachine``.  The returned dictionary is the unmodified
    output of the selected model wrapper.
    """

    def __init__(
        self,
        motion_detector: MotionDetector | None = None,
        breathing_detector: BreathingDetector | None = None,
    ) -> None:
        self.motion_detector = motion_detector or MotionDetector()
        self.breathing_detector = breathing_detector or BreathingDetector()
        self._motion_loaded = False
        self._breathing_loaded = False

    def predict(self, current_state: Any, input) -> dict[str, float]:
        """Run only the detector selected by ``current_state``.

        The caller supplies motion features in motion mode and a prepared
        Attention-CNN ROI tensor in breathing mode.  The manager does not run
        the inactive model and does not change the controller state.
        """
        mode = self._normalise_mode(current_state)
        if mode == "motion":
            self._ensure_motion_loaded()
            return self.motion_detector.predict(input)
        if mode == "breathing":
            self._ensure_breathing_loaded()
            return self.breathing_detector.predict(input)
        raise ValueError(f"Unsupported inference mode: {mode!r}")

    def load_models(self) -> None:
        """Load both model weights during application startup.

        Loading is not inference: ``predict`` still invokes only the detector
        selected by the current mode.
        """
        self._ensure_motion_loaded()
        self._ensure_breathing_loaded()

    def _ensure_motion_loaded(self) -> None:
        if not self._motion_loaded:
            self.motion_detector.load_model()
            self._motion_loaded = True

    def _ensure_breathing_loaded(self) -> None:
        if not self._breathing_loaded:
            self.breathing_detector.load_model()
            self._breathing_loaded = True

    @staticmethod
    def _normalise_mode(current_state: Any) -> str:
        """Extract and normalise the mode exposed by the controller."""
        if isinstance(current_state, dict):
            value = current_state.get("mode")
        else:
            value = getattr(current_state, "mode", current_state)
        value = getattr(value, "value", value)
        if not isinstance(value, str):
            raise TypeError("current_state must provide a string mode")

        aliases = {
            "motion": "motion",
            "motion_mode": "motion",
            "breathing": "breathing",
            "breathing_mode": "breathing",
        }
        try:
            return aliases[value.strip().lower()]
        except KeyError as exc:
            raise ValueError(f"Unsupported inference mode: {value!r}") from exc
