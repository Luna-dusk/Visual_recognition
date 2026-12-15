"""Interpret the validated motion and breathing runtime decisions."""

from __future__ import annotations

from enum import Enum
from typing import Any


class PersonStatus(str, Enum):
    ACTIVE_PERSON = "ACTIVE_PERSON"
    SITTING_PERSON = "SITTING_PERSON"
    NORMAL_PERSON = "NORMAL_PERSON"
    FALL_SUSPECT = "FALL_SUSPECT"
    FALL_PERSON = "FALL_PERSON"
    STATIC_PERSON = "STATIC_PERSON"
    DANGER_PERSON = "DANGER_PERSON"
    NO_PERSON = "NO_PERSON"


class ResultParser:
    """Translate outputs without replacing either original decision policy."""

    def __init__(self, breathing_threshold: float = 0.40) -> None:
        if not 0.0 <= breathing_threshold <= 1.0:
            raise ValueError("breathing_threshold must be between 0 and 1")
        self.breathing_threshold = float(breathing_threshold)

    def parse(
        self,
        mode: Any,
        result: dict[str, float],
        fall_confirmation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        value = getattr(mode, "value", mode)
        value = value.get("mode") if isinstance(value, dict) else value
        normalised = str(value).strip().lower()
        if normalised in ("motion", "motion_mode"):
            return self.parse_motion(result, fall_confirmation)
        if normalised in ("breathing", "breathing_mode"):
            return self.parse_breathing(result)
        raise ValueError(f"Unsupported parser mode: {value!r}")

    def parse_motion(
        self,
        result: dict[str, float],
        fall_confirmation: dict[str, Any] | None,
    ) -> dict[str, Any]:
        labels = ("walk", "sit", "fall", "normal")
        probabilities = {label: self._probability(result[label], label) for label in labels}
        action = max(labels, key=lambda label: (probabilities[label], label == "fall"))
        confirmed_state = (fall_confirmation or {}).get("state")

        if confirmed_state == "confirmed_fall":
            status, description = PersonStatus.FALL_PERSON, "确认跌倒"
        elif confirmed_state in ("fall", "fall_suspect"):
            status, description = PersonStatus.FALL_SUSPECT, "跌倒确认中"
        elif action == "walk":
            status, description = PersonStatus.ACTIVE_PERSON, "活动人员：行走"
        elif action == "sit":
            status, description = PersonStatus.SITTING_PERSON, "坐下人员（非跌倒）"
        elif action == "normal":
            status, description = PersonStatus.NORMAL_PERSON, "静止候选"
        else:
            status, description = PersonStatus.NORMAL_PERSON, "运动状态未知"
        return self._response(status, "motion", probabilities[action], description, action, probabilities)

    def parse_breathing(self, result: dict[str, float]) -> dict[str, Any]:
        probability = self._probability(result["breathing_probability"], "breathing_probability")
        if probability >= self.breathing_threshold:
            return self._response(
                PersonStatus.STATIC_PERSON,
                "breathing",
                probability,
                "静止生命人员：检测到呼吸",
                "breathing_detected",
                {"breathing_probability": probability},
            )
        return self._response(
            PersonStatus.NO_PERSON,
            "breathing",
            1.0 - probability,
            "未检测到呼吸信号",
            "breathing_not_detected",
            {"breathing_probability": probability},
        )

    @staticmethod
    def _response(status: PersonStatus, mode: str, confidence: float, description: str, source_label: str, probabilities: dict[str, float]) -> dict[str, Any]:
        return {
            "status": status.value,
            "mode": mode,
            "confidence": float(confidence),
            "description": description,
            "source_label": source_label,
            "probabilities": probabilities,
        }

    @staticmethod
    def _probability(value: float, name: str) -> float:
        probability = float(value)
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
        return probability
