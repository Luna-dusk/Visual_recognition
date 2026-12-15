"""Cloud-side persistence for the gateway: RDS MySQL + REDIS cache.

Loaded by ``cloud_gateway.py`` on the ECS when the corresponding environment
variables are set; everything degrades gracefully so the gateway keeps
serving the dashboard even if the databases are unreachable.

Environment variables (set in the systemd unit on the ECS):
    RDS_HOST / RDS_PORT / RDS_USER / RDS_PASSWORD / RDS_DATABASE
    REDIS_HOST / REDIS_PORT / REDIS_PASSWORD

MySQL access uses PyMySQL (pure python, one small pip install on the ECS);
REDIS uses a tiny RESP client implemented inline so no redis-py is required.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from datetime import datetime
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    timestamp DATETIME NOT NULL,
    mode VARCHAR(16) NOT NULL,
    status VARCHAR(32),
    confidence DOUBLE,
    activity DOUBLE,
    breathing_probability DOUBLE,
    fall_probability DOUBLE,
    description TEXT,
    INDEX ix_detections_timestamp (timestamp)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""

LATEST_KEY = "yanbo:latest_detection"
STATS_KEY = "yanbo:stats:day:{day}"


def mysql_available() -> bool:
    try:
        import pymysql  # noqa: F401
        return True
    except ImportError:
        return False


class RdsStore:
    """Write detections into RDS MySQL (same schema as the local SQLite store)."""

    def __init__(self, host: str, port: int, user: str, password: str, database: str) -> None:
        if not mysql_available():
            raise RuntimeError("PyMySQL not installed on ECS")
        import pymysql
        self._pymysql = pymysql
        self._params = dict(host=host, port=port, user=user, password=password,
                            database=database, charset="utf8mb4",
                            connect_timeout=5, read_timeout=5, write_timeout=5)
        self._lock = threading.Lock()
        self._ensure_schema()
        self.failed_writes = 0

    def _connect(self):
        return self._pymysql.connect(**self._params)

    def _ensure_schema(self) -> None:
        with self._lock, self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(SCHEMA)
            conn.commit()

    def record(self, row: dict[str, Any]) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """INSERT INTO detections
                               (timestamp, mode, status, confidence, activity,
                                breathing_probability, fall_probability, description)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                            (row.get("timestamp"), row.get("mode"), row.get("status"),
                             row.get("confidence"), row.get("activity"),
                             row.get("breathing_probability"), row.get("fall_probability"),
                             row.get("description")),
                        )
                    conn.commit()
            except Exception:
                self.failed_writes += 1  # dashboard serving never blocks on DB


class SimpleRedis:
    """Minimal RESP client: enough for SET/GET/INCR/EXPIRE with auth."""

    def __init__(self, host: str, port: int, password: str) -> None:
        self._addr = (host, port)
        self._password = password
        self._lock = threading.Lock()
        self.failed_writes = 0

    def _command(self, *parts: bytes | str) -> bytes | None:
        encoded = [p.encode() if isinstance(p, str) else p for p in parts]
        payload = b"*" + str(len(encoded)).encode() + b"\r\n"
        for part in encoded:
            payload += b"$" + str(len(part)).encode() + b"\r\n" + part + b"\r\n"
        with self._lock:
            try:
                sock = socket.create_connection(self._addr, timeout=5)
            except OSError:
                self.failed_writes += 1
                return None
            try:
                sock.sendall(payload)
                buf = b""
                deadline = time.time() + 5
                while time.time() < deadline:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                    if _resp_complete(buf):
                        break
                return buf
            except OSError:
                self.failed_writes += 1
                return None
            finally:
                sock.close()

    def auth_ok(self) -> bool:
        reply = self._command("AUTH", self._password)
        return reply is not None and b"+OK" in reply

    def set_json(self, key: str, value: dict, ttl_s: int = 0) -> None:
        reply = self._command("SET", key, json.dumps(value, ensure_ascii=False))
        if reply is None or b"ERR" in reply:
            self.failed_writes += 1
            return
        if ttl_s:
            self._command("EXPIRE", key, str(ttl_s))

    def incr_day_counter(self, day: str, field: str) -> None:
        key = STATS_KEY.format(day=day)
        self._command("HINCRBY", key, field, "1")
        self._command("EXPIRE", key, "172800")


def _resp_complete(buf: bytes) -> bool:
    """RESP responses end with CRLF; simple length check for our commands."""
    return buf.count(b"\r\n") >= 1 and (buf[0:1] in (b"+", b"-", b":", b"$", b"*"))


class CloudPersistence:
    """Facade the gateway calls per event; never raises, only counts failures."""

    def __init__(self) -> None:
        self.rds: RdsStore | None = None
        self.redis: SimpleRedis | None = None
        self._lock = threading.Lock()

    def configure(self, cfg: dict[str, str]) -> list[str]:
        notes: list[str] = []
        with self._lock:
            if cfg.get("RDS_HOST"):
                try:
                    self.rds = RdsStore(
                        cfg["RDS_HOST"], int(cfg.get("RDS_PORT", "3306")),
                        cfg.get("RDS_USER", "root"), cfg.get("RDS_PASSWORD", ""),
                        cfg.get("RDS_DATABASE", "yanbo"),
                    )
                    notes.append("RDS: connected")
                except Exception as exc:
                    self.rds = None
                    notes.append(f"RDS: unavailable ({exc})")
            if cfg.get("REDIS_HOST"):
                try:
                    redis = SimpleRedis(
                        cfg["REDIS_HOST"], int(cfg.get("REDIS_PORT", "6379")),
                        cfg.get("REDIS_PASSWORD", ""),
                    )
                    if redis.auth_ok():
                        self.redis = redis
                        notes.append("REDIS: connected")
                    else:
                        notes.append("REDIS: auth failed")
                except Exception as exc:
                    notes.append(f"REDIS: unavailable ({exc})")
        return notes

    def record_detection(self, event: dict[str, Any]) -> None:
        """Persist one detection event; safe to call from the ingest thread."""
        if not isinstance(event.get("timestamp"), str) or "mode" not in event:
            return  # not a detection row (e.g. mode_change) — skip silently
        row = {
            "timestamp": event["timestamp"],
            "mode": event["mode"],
            "status": event.get("status"),
            "confidence": event.get("confidence"),
            "activity": event.get("activity"),
            "breathing_probability": event.get("breathing_probability"),
            "fall_probability": (event.get("probabilities") or {}).get("fall"),
            "description": event.get("description"),
        }
        if self.rds is not None:
            self.rds.record(row)
        if self.redis is not None:
            self.redis.set_json(LATEST_KEY, event, ttl_s=3600)
            day = event["timestamp"][:10]
            field = (event.get("status") or event.get("mode") or "unknown")
            self.redis.incr_day_counter(day, field)


PERSISTENCE = CloudPersistence()
