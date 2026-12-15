"""Cloud-side gateway: receive detections pushed from the field computer
and rebroadcast them to dashboard viewers on one port.

Deploy on the ECS (replaces the plain page server).  Everything stays in the
standard library so the 1C/2G ARM box needs zero pip installs.

Usage on ECS:
    python3 cloud_gateway.py --port 8765 --upstream-token <secret>
Field side pushes:
    POST http://121.36.28.179:8765/ingest  (X-Auth-Token header)
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from cloud_store import PERSISTENCE

DASHBOARD_PAGE = Path(__file__).resolve().parent / "web_dashboard" / "index.html"


def load_dashboard_page() -> bytes:
    if DASHBOARD_PAGE.exists():
        return DASHBOARD_PAGE.read_bytes()
    return b"<h1>Dashboard page not found</h1>"


class Hub:
    """Latest-event cache + per-viewer bounded queues."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: dict[int, queue.Queue] = {}
        self._next_id = 0
        self._latest: tuple[dict, float] | None = None

    def register(self) -> tuple[int, queue.Queue]:
        q: queue.Queue = queue.Queue(maxsize=16)
        with self._lock:
            cid = self._next_id
            self._next_id += 1
            self._clients[cid] = q
            # New viewers immediately get the latest event (plain dict; the
            # writer path re-attaches data_age_ms at send time).
            if self._latest is not None:
                try:
                    q.put_nowait(dict(self._latest[0], data_age_ms=0))
                except queue.Full:
                    pass
        return cid, q

    def unregister(self, cid: int) -> None:
        with self._lock:
            self._clients.pop(cid, None)

    def broadcast(self, event: dict) -> None:
        message = (dict(event), time.monotonic())
        with self._lock:
            self._latest = message
            targets = list(self._clients.values())
        for q in targets:
            try:
                # Queue carries the plain event; the /ws writer computes
                # data_age_ms at send time (queue is also pre-seeded with
                # dicts, so never enqueue tuples here).
                q.put_nowait(dict(event))
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(dict(event))
                except (queue.Empty, queue.Full):
                    pass


HUB = Hub()


def ws_frame(payload: bytes, opcode: int = 1) -> bytes:
    size = len(payload)
    if size < 126:
        header = bytes([0x80 | opcode, size])
    elif size < 65536:
        header = bytes([0x80 | opcode, 126]) + size.to_bytes(2, "big")
    else:
        header = bytes([0x80 | opcode, 127]) + size.to_bytes(8, "big")
    return header + payload


def ws_accept(key: str) -> str:
    import base64
    import hashlib
    magic = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
    return base64.b64encode(hashlib.sha1((key + magic).encode()).digest()).decode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "YanboGateway/1.0"
    token: str = ""

    def log_message(self, fmt, *args):  # keep logs quiet
        pass

    def _send_json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            body = load_dashboard_page()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/ws":
            key = self.headers.get("Sec-WebSocket-Key")
            if not key:
                self.send_error(400, "Invalid WebSocket request")
                return
            self.send_response(101, "Switching Protocols")
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", ws_accept(key))
            self.end_headers()
            cid, q = HUB.register()
            try:
                while True:
                    try:
                        event = q.get(timeout=15)
                    except queue.Empty:
                        self.wfile.write(ws_frame(b"", 9))  # ping keepalive
                        self.wfile.flush()
                        continue
                    # Events are plain dicts; data_age_ms was stamped by the
                    # cache-seed/broadcast path already.
                    self.wfile.write(ws_frame(json.dumps(event, ensure_ascii=False).encode()))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                HUB.unregister(cid)
            return
        self.send_error(404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path != "/ingest":
            self.send_error(404)
            return
        if not hmac.compare_digest(self.headers.get("X-Auth-Token", ""), self.token):
            self._send_json(401, {"ok": False, "error": "bad token"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1_000_000:
                self._send_json(413, {"ok": False, "error": "too large"})
                return
            event = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"ok": False, "error": "bad json"})
            return
        if not isinstance(event, dict):
            self._send_json(400, {"ok": False, "error": "not an object"})
            return
        # Persist first (RDS + REDIS), then broadcast — a slow/failing DB must
        # not delay viewers, so record_detection is failure-tolerant.
        PERSISTENCE.record_detection(event)
        HUB.broadcast(event)
        self._send_json(200, {"ok": True})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--upstream-token", required=True,
                        help="Shared secret the field computer must send")
    args = parser.parse_args()
    Handler.token = args.upstream_token
    # Optional persistence: enable by exporting RDS_*/REDIS_* variables in
    # the systemd unit.  Without them the gateway still serves the dashboard.
    cfg = {k: v for k, v in os.environ.items()
           if k.startswith(("RDS_", "REDIS_"))}
    for note in PERSISTENCE.configure(cfg):
        print(f"persistence: {note}", flush=True)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"cloud gateway listening on 0.0.0.0:{args.port} "
          f"(dashboard + ws + /ingest)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
