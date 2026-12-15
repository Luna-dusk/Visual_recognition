"""Fall confirmation with capture-time evidence and post-fall observation."""

from __future__ import annotations

from collections import deque
import time
import math
from typing import Any


class FallConfirmation:
    """Combine motion classification with temporal evidence for an alert."""

    IDLE = "idle"
    SIT = "sit"
    WALK = "walk"
    FALL = "fall"
    FALL_SUSPECT = "fall_suspect"
    CONFIRMED_FALL = "confirmed_fall"

    # Fusion deployment profile: keep two-stage confirmation, but allow a
    # genuine fall to be reported before its short high-motion interval has
    # disappeared from the rolling point-cloud window.
    FALL_CONFIRM_COUNT = 4
    FALL_CANCEL_COUNT = 2
    POST_FALL_STILL_TIME = 1.0
    ACTION_CONTEXT_WINDOW = 3.0
    ACTION_LOCK_DURATION = 4.0
    VY_UPWARD_THRESHOLD = 0.2
    VY_DOWNWARD_THRESHOLD = -0.2
    MOTION_SPIKE_THRESHOLD = 0.85
    MOTION_SPIKE_WINDOW = 2.0
    STILL_MOTION_THRESHOLD = 0.15

    def __init__(self) -> None:
        self.prediction_history: deque[dict[str, Any]] = deque(maxlen=80)
        self.state_history: deque[tuple[float, str]] = deque(maxlen=20)
        self.recent_actions: deque[dict[str, Any]] = deque(maxlen=40)
        self.reset()

    def reset(self) -> None:
        self.state = self.IDLE
        self.state_start_time = time.monotonic()
        self.last_timestamp: float | None = None
        self.consecutive_fall = 0
        self.consecutive_non_fall = 0
        self.fall_suspect_start: float | None = None
        self.last_transition_reason = ""
        self.locked_action: str | None = None
        self.locked_action_time: float | None = None
        self.prediction_history.clear()
        self.state_history.clear()
        self.recent_actions.clear()

    def update(
        self,
        prediction: str,
        confidence: float,
        motion_strength: float = 0.0,
        velocity_y_mean: float = 0.0,
        *,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Consume one fresh evidence observation.

        ``unknown`` is intentionally accepted while the 25-step model window
        is filling, just as in the original GUI.  Those records are required
        for the two-second motion-spike validation. ``velocity_y_mean`` is
        a legacy name for measured gravity-aligned vertical velocity; radial
        Doppler must not be substituted. Omit it when unavailable.

        Supply capture time for buffered observations and replay. Without an
        explicit timestamp, a monotonic processing clock is used.
        """
        current_time = time.monotonic() if timestamp is None else float(timestamp)
        if not all(math.isfinite(v) for v in (current_time, confidence, motion_strength, velocity_y_mean)):
            raise ValueError("Fall confirmation requires finite inputs")
        if self.last_timestamp is not None and current_time <= self.last_timestamp:
            raise ValueError("Fall confirmation timestamps must strictly increase")
        if self.last_timestamp is None:
            self.state_start_time = current_time
        self.last_timestamp = current_time
        event = {
            "time": current_time,
            "prediction": prediction,
            "confidence": float(confidence),
            "motion": float(motion_strength),
            "vy": float(velocity_y_mean),
        }
        self.recent_actions.append(event)
        self.prediction_history.append(event)

        if prediction == "sit" and confidence > 0.7:
            self.locked_action, self.locked_action_time = "sit", current_time
        if velocity_y_mean > self.VY_UPWARD_THRESHOLD and motion_strength > 1.0:
            self.locked_action, self.locked_action_time = "stand_up", current_time
        if self.locked_action_time is not None and current_time - self.locked_action_time > self.ACTION_LOCK_DURATION:
            self.locked_action = self.locked_action_time = None

        is_locked = self.locked_action is not None
        is_moving_up = velocity_y_mean > self.VY_UPWARD_THRESHOLD
        is_moving_down = velocity_y_mean < self.VY_DOWNWARD_THRESHOLD
        raw_fall = prediction == "fall" and confidence > 0.25
        still = self._check_still(prediction)
        valid_fall = False
        rejected_reason = ""
        if raw_fall:
            if is_locked:
                rejected_reason = f"action_locked:{self.locked_action}"
            elif is_moving_up:
                rejected_reason = f"moving_up:vy={velocity_y_mean:.3f}"
            elif not self._has_motion_spike(current_time):
                rejected_reason = f"no_motion_spike:max={self._get_max_recent_motion(current_time):.3f}"
            else:
                valid_fall = True

        if valid_fall:
            self.consecutive_fall += 1
            self.consecutive_non_fall = 0
        else:
            self.consecutive_non_fall += 1
            if not is_locked:
                self.consecutive_fall = 0

        had_action, last_action = self._check_action_context(current_time)
        debug = {
            "model_prediction": prediction,
            "evidence_timestamp": current_time,
            "confidence": float(confidence),
            "motion_strength": float(motion_strength),
            "velocity_y_mean": float(velocity_y_mean),
            "is_moving_up": is_moving_up,
            "is_moving_down": is_moving_down,
            "raw_fall": raw_fall,
            "valid_fall": valid_fall,
            "fall_rejected_reason": rejected_reason,
            "is_still": still,
            "consecutive_fall": self.consecutive_fall,
            "consecutive_non_fall": self.consecutive_non_fall,
            "had_recent_action": had_action,
            "last_action": last_action,
            "locked_action": self.locked_action,
            "is_locked": is_locked,
            "history_count_2s": self._recent_history_count(current_time),
            "max_recent_motion": self._get_max_recent_motion(current_time),
            "reason": "",
        }

        if raw_fall and not valid_fall:
            debug["reason"] = f"fall_ignored:{rejected_reason}"
            if self.state == self.FALL_SUSPECT:
                self.state = self._model_to_state(prediction)
                self.last_transition_reason = rejected_reason
                self.state_start_time = current_time
                self.state_history.append((current_time, self.state))
            return self._response(False, raw_fall, valid_fall, still, debug)

        new_state = self._determine_next_state(
            current_time, prediction, valid_fall, still, had_action, last_action, is_locked
        )
        should_alert = False
        if new_state != self.state:
            self.state = new_state
            self.state_start_time = current_time
            self.state_history.append((current_time, new_state))
            debug["reason"] = self.last_transition_reason
            should_alert = new_state == self.CONFIRMED_FALL
        return self._response(should_alert, raw_fall, valid_fall, still, debug)

    def _response(self, should_alert: bool, raw_fall: bool, valid_fall: bool, still: bool, debug: dict[str, Any]) -> dict[str, Any]:
        return {
            "state": self.state,
            "confirmed": should_alert,
            "still_candidate": still and self.state == self.IDLE,
            "raw_fall": raw_fall,
            "valid_fall": valid_fall,
            "reason": debug["reason"],
            "debug": debug,
        }

    def _model_to_state(self, prediction: str) -> str:
        return {"sit": self.SIT, "walk": self.WALK, "fall": self.FALL, "normal": self.IDLE, "still": self.IDLE}.get(prediction, self.IDLE)

    def _has_motion_spike(self, current_time: float) -> bool:
        recent = [item for item in self.prediction_history if current_time - item["time"] <= self.MOTION_SPIKE_WINDOW]
        return len(recent) >= 10 and max(item["motion"] for item in recent) >= self.MOTION_SPIKE_THRESHOLD

    def _recent_history_count(self, current_time: float) -> int:
        return sum(1 for item in self.prediction_history if current_time - item["time"] <= self.MOTION_SPIKE_WINDOW)

    def _get_max_recent_motion(self, current_time: float) -> float:
        recent = [item["motion"] for item in self.prediction_history if current_time - item["time"] <= self.MOTION_SPIKE_WINDOW]
        return max(recent, default=0.0)

    def _check_still(self, prediction: str) -> bool:
        if len(self.prediction_history) < 5:
            return False
        recent = list(self.prediction_history)[-5:]
        normal_count = sum(item["prediction"] in ("normal", "still") for item in recent)
        low_motion = sum(item["motion"] for item in recent) / len(recent) < self.STILL_MOTION_THRESHOLD
        return normal_count >= 3 and low_motion and prediction in ("normal", "still")

    def _check_action_context(self, current_time: float) -> tuple[bool, str | None]:
        if len(self.recent_actions) < 3:
            return False, None
        recent = [item for item in self.recent_actions if current_time - item["time"] <= self.ACTION_CONTEXT_WINDOW]
        for action in reversed(recent):
            if action["prediction"] in ("sit", "walk") and action["confidence"] > 0.5:
                return True, action["prediction"]
        for action in reversed(recent):
            if action["vy"] > self.VY_UPWARD_THRESHOLD:
                return True, "stand_up"
            if action["vy"] < self.VY_DOWNWARD_THRESHOLD:
                return True, "moving_down"
        return False, None

    @staticmethod
    def _is_fall_likely_misclassification(had_action: bool, last_action: str | None) -> bool:
        # Walking and a downward velocity are normal precursors of a real
        # fall, so treating either as an automatic cancellation was too
        # strict in the fused live stream.  Retain sit/stand-up suppression
        # for the most common non-fall false alarms.
        return had_action and last_action in ("sit", "stand_up")

    def _determine_next_state(self, now: float, prediction: str, valid_fall: bool, still: bool, had_action: bool, last_action: str | None, is_locked: bool) -> str:
        if self.state == self.CONFIRMED_FALL:
            return self.CONFIRMED_FALL
        # Observe post-fall stillness before the generic non-fall branch.
        # valid_fall and still cannot both be true, so the old order bypassed
        # this observation as soon as the classifier returned normal/still.
        if self.state == self.FALL_SUSPECT:
            if is_locked or self._is_fall_likely_misclassification(had_action, last_action):
                self.last_transition_reason = "fall_cancelled:action_context"
                return self._model_to_state(prediction)
            if valid_fall and self.consecutive_fall >= self.FALL_CONFIRM_COUNT:
                self.last_transition_reason = f"confirmed:consecutive_fall={self.consecutive_fall}"
                return self.CONFIRMED_FALL
            if prediction in ("normal", "still") and self.prediction_history[-1]["motion"] < self.STILL_MOTION_THRESHOLD:
                if still and self.fall_suspect_start is not None and now - self.fall_suspect_start >= self.POST_FALL_STILL_TIME:
                    self.last_transition_reason = "confirmed:post_fall_still"
                    return self.CONFIRMED_FALL
                return self.FALL_SUSPECT
            if self.consecutive_non_fall >= self.FALL_CANCEL_COUNT:
                self.last_transition_reason = "fall_cancelled:non_fall_evidence"
                return self._model_to_state(prediction)
            return self.FALL_SUSPECT
        if not valid_fall:
            if prediction == "fall":
                return self.state
            new_state = self._model_to_state(prediction)
            if prediction in ("sit", "walk"):
                self.last_transition_reason = f"model_prediction:{prediction}"
            elif prediction in ("normal", "still"):
                self.last_transition_reason = f"still_after:{last_action}" if had_action else "still"
            return new_state
        if self.state in (self.IDLE, self.SIT, self.WALK, self.FALL):
            if self.consecutive_fall >= 2 and not is_locked:
                if self._is_fall_likely_misclassification(had_action, last_action):
                    self.last_transition_reason = f"fall_ignored:context={last_action}"
                    return self._model_to_state(prediction)
                self.fall_suspect_start = now
                self.last_transition_reason = f"consecutive_fall:{self.consecutive_fall}"
                return self.FALL_SUSPECT
            return self.FALL
        return self.state
