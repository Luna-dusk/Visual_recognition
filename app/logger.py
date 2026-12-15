"""CSV logging for command-line detection results."""

from __future__ import annotations

import csv
import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from app.analytics import DetectionStore


class DetectionLogger:
    """Queue human-readable detection events for low-latency CSV persistence.

    Radar/model code only enqueues a small dictionary.  A background writer
    owns file I/O so opening and flushing the CSV cannot pause UART handling.
    """

    FIELDNAMES = (
        "timestamp",
        "mode",
        "walk",
        "sit",
        "fall",
        "motion_score",
        "breathing_probability",
        "final_status",
        "description",
    )

    def __init__(self, log_path: str | Path | None = None, database_path: str | Path | None = None) -> None:
        project_dir = Path(__file__).resolve().parents[1]
        self.log_path = Path(log_path) if log_path else (
            project_dir / "results" / "detection_log.csv"
        )
        self._rows: queue.Queue[dict[str, str] | None] = queue.Queue(maxsize=1024)
        self.fall_diagnostics_path = self.log_path.with_name("fall_confirmation_log.csv")
        self.database_path = Path(database_path) if database_path else project_dir / "results" / "detections.sqlite3"
        self.store = DetectionStore(self.database_path)
        self._closed = False
        self._writer = threading.Thread(
            target=self._write_loop,
            name="detection-csv-writer",
            daemon=True,
        )
        self._writer.start()

    def log_detection(
        self,
        mode: str,
        motion_result: dict[str, float] | None = None,
        breathing_result: dict[str, float] | None = None,
        final_result: dict[str, Any] | None = None,
        fall_confirmation: dict[str, Any] | None = None,
        motion_features: dict[str, float] | None = None,
        timestamp: datetime | None = None,
    ) -> Path:
        """Append a result row and return the CSV path.

        ``final_result`` is the dictionary returned by ``ResultParser``.  The
        inactive detector's columns intentionally remain blank.
        """
        motion_result = motion_result or {}
        breathing_result = breathing_result or {}
        final_result = final_result or {}
        event_time = timestamp or datetime.now()
        row = {
            "timestamp": event_time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": self._mode_label(mode),
            "walk": self._number(motion_result.get("walk")),
            "sit": self._number(motion_result.get("sit")),
            "fall": self._number(motion_result.get("fall")),
            "motion_score": self._number(motion_result.get("motion_score")),
            "breathing_probability": self._number(breathing_result.get("breathing_probability")),
            "final_status": final_result.get("status", ""),
            "description": final_result.get("description", ""),
        }
        row["_database"] = {
            "timestamp": row["timestamp"], "mode": str(mode), "status": final_result.get("status", ""),
            "confidence": final_result.get("confidence"), "activity": motion_result.get("motion_score"),
            "breathing_probability": breathing_result.get("breathing_probability"),
            "fall_probability": motion_result.get("fall"), "description": final_result.get("description", ""),
        }
        if fall_confirmation is not None:
            debug = fall_confirmation.get("debug", {})
            row["_fall_diagnostic"] = {
                "timestamp": row["timestamp"],
                "model_label": debug.get("model_prediction", ""),
                "model_confidence": self._number(debug.get("confidence")),
                "raw_fall": str(bool(fall_confirmation.get("raw_fall"))),
                "valid_fall": str(bool(fall_confirmation.get("valid_fall"))),
                "state": str(fall_confirmation.get("state", "")),
                "confirmed_now": str(bool(fall_confirmation.get("confirmed"))),
                "reject_reason": str(debug.get("fall_rejected_reason", "")),
                "transition_reason": str(debug.get("reason", "")),
                "locked_action": str(debug.get("locked_action") or ""),
                "last_action": str(debug.get("last_action") or ""),
                "history_count_2s": str(debug.get("history_count_2s", "")),
                "max_motion_2s": self._number(debug.get("max_recent_motion")),
                "motion_strength": self._number((motion_features or {}).get("motion_strength")),
                "velocity_y_mean": self._number((motion_features or {}).get("velocity_y_mean")),
            }
        # When disk I/O is temporarily slower than detection, retain the most
        # recent records rather than blocking the real-time inference loop.
        try:
            self._rows.put_nowait(row)
        except queue.Full:
            try:
                self._rows.get_nowait()
            except queue.Empty:
                pass
            self._rows.put_nowait(row)
        return self.log_path

    def close(self, timeout: float = 2.0) -> None:
        """Flush queued records before the application exits."""
        if self._closed:
            return
        self._closed = True
        self._rows.put(None)
        self._writer.join(timeout=timeout)

    def _write_loop(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        diagnostic_fields = (
            "timestamp", "model_label", "model_confidence", "raw_fall", "valid_fall", "state", "confirmed_now",
            "reject_reason", "transition_reason", "locked_action", "last_action", "history_count_2s",
            "max_motion_2s", "motion_strength", "velocity_y_mean",
        )
        with self.log_path.open("a", newline="", encoding="utf-8-sig") as file, self.fall_diagnostics_path.open("a", newline="", encoding="utf-8-sig") as diagnostic_file:
            writer = csv.DictWriter(file, fieldnames=self.FIELDNAMES)
            diagnostic_writer = csv.DictWriter(diagnostic_file, fieldnames=diagnostic_fields)
            if self.log_path.stat().st_size == 0:
                writer.writeheader()
            if self.fall_diagnostics_path.stat().st_size == 0:
                diagnostic_writer.writeheader()
            while True:
                row = self._rows.get()
                if row is None:
                    file.flush()
                    return
                database_row = row.pop("_database", None)
                fall_diagnostic = row.pop("_fall_diagnostic", None)
                writer.writerow(row)
                if fall_diagnostic is not None:
                    diagnostic_writer.writerow(fall_diagnostic)
                if database_row is not None:
                    self.store.record(database_row)
                # A bounded batch reduces disk calls while keeping recent
                # results visible in the CSV during a live demonstration.
                if self._rows.empty():
                    file.flush()
                    diagnostic_file.flush()

    @staticmethod
    def _mode_label(mode: str) -> str:
        labels = {
            "motion": "运动模式",
            "motion_mode": "运动模式",
            "breathing": "呼吸模式",
            "breathing_mode": "呼吸模式",
        }
        return labels.get(str(mode).strip().lower(), str(mode))

    @staticmethod
    def _number(value: Any) -> str:
        return "" if value is None else f"{float(value):.6f}"
