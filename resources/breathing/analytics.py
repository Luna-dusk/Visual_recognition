"""SQLite history, daily health analytics, and optional WeCom notifications."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import urllib.request
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any


class DetectionStore:
    """Small, dependency-free SQLite event store safe to call from one writer."""

    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, mode TEXT NOT NULL,
                    status TEXT, confidence REAL, activity REAL,
                    breathing_probability REAL, fall_probability REAL,
                    description TEXT
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS ix_detections_timestamp ON detections(timestamp)")

    def record(self, row: dict[str, Any]) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """INSERT INTO detections
                   (timestamp, mode, status, confidence, activity, breathing_probability, fall_probability, description)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (row["timestamp"], row["mode"], row.get("status"), row.get("confidence"),
                 row.get("activity"), row.get("breathing_probability"), row.get("fall_probability"),
                 row.get("description")),
            )

    def rows_for_day(self, report_day: date) -> list[sqlite3.Row]:
        start = datetime.combine(report_day, datetime.min.time())
        end = start + timedelta(days=1)
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM detections WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp",
                (start.isoformat(sep=" "), end.isoformat(sep=" ")),
            ).fetchall()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection


class DataAnalytics:
    """Generate a JSON-friendly daily report from stored radar decisions.

    Health score is a transparent operational indicator (not a medical diagnosis):
    starts at 100, then applies reductions for confirmed falls, danger states and
    unusually low active-event share.
    """

    def __init__(self, database_path: str | Path) -> None:
        self.store = DetectionStore(database_path)

    def generate_daily_report(self, report_day: date | str | None = None) -> dict[str, Any]:
        if report_day is None:
            report_day = date.today()
        if isinstance(report_day, str):
            report_day = date.fromisoformat(report_day)
        rows = self.store.rows_for_day(report_day)
        counts = Counter(row["status"] or "UNKNOWN" for row in rows)
        total = len(rows)
        state_ratios = {state: round(count / total, 4) for state, count in sorted(counts.items())} if total else {}
        hourly: dict[str, list[float]] = {}
        for row in rows:
            if row["activity"] is None:
                continue
            hour = row["timestamp"][:13] + ":00"
            hourly.setdefault(hour, []).append(float(row["activity"]))
        activity_curve = [
            {"time": hour, "activity": round(sum(values) / len(values), 4)}
            for hour, values in sorted(hourly.items())
        ]
        falls = counts["FALL_PERSON"]
        danger = counts["DANGER_PERSON"] + counts["FALL_SUSPECT"]
        active_ratio = state_ratios.get("ACTIVE_PERSON", 0.0)
        score = max(0, min(100, round(100 - falls * 35 - danger * 10 - (10 if total and active_ratio < 0.02 else 0))))
        return {
            "date": report_day.isoformat(), "sample_count": total,
            "state_counts": dict(sorted(counts.items())), "state_ratios": state_ratios,
            "activity_curve": activity_curve, "health_score": score,
            "health_score_note": "Operational indicator only; not a medical diagnosis.",
        }

    def write_daily_report(self, output_path: str | Path, report_day: date | str | None = None) -> Path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.generate_daily_report(report_day), ensure_ascii=False, indent=2), encoding="utf-8")
        return output


class WeComNotifier:
    """Send confirmed-fall notifications to a WeCom group robot webhook."""

    def __init__(self, webhook_url: str | None = None, cooldown_seconds: float = 300) -> None:
        self.webhook_url = webhook_url or os.getenv("WECOM_WEBHOOK_URL", "")
        self.cooldown_seconds = cooldown_seconds
        self._last_sent = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.webhook_url)

    def notify_fall(self, event: dict[str, Any]) -> bool:
        if not self.enabled:
            print("企业微信告警未发送：未配置 WECOM_WEBHOOK_URL 或 --wecom-webhook。")
            return False
        if time.monotonic() - self._last_sent < self.cooldown_seconds:
            print("企业微信告警未重复发送：仍在 5 分钟冷却时间内。")
            return False
        try:
            text = "【跌倒告警】检测到确认跌倒\n时间：{}\n置信度：{:.0%}\n请尽快确认现场情况。".format(
                event.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                float(event.get("confidence", 0)),
            )
            payload = json.dumps({"msgtype": "text", "text": {"content": text}}, ensure_ascii=False).encode("utf-8")
            request = urllib.request.Request(
                self.webhook_url,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                response_data = json.loads(response.read().decode("utf-8"))
                errcode = int(response_data.get("errcode", -1))
                ok = 200 <= response.status < 300 and errcode == 0
                if not ok:
                    print(
                        "企业微信告警发送失败："
                        f"HTTP {response.status}, errcode={errcode}, "
                        f"errmsg={response_data.get('errmsg', 'unknown')}"
                    )
        except Exception as exc:
            print(f"企业微信告警发送失败：{exc}")
            return False
        if ok:
            self._last_sent = time.monotonic()
            print("企业微信跌倒告警已发送。")
        return ok
