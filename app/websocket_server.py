"""Dashboard host with bounded, independent WebSocket client writers."""
from __future__ import annotations

import base64
import hashlib
import json
import queue
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


PROJECT_DIR = Path(__file__).resolve().parents[1]
DASHBOARD_PAGE = PROJECT_DIR / "web_dashboard" / "index.html"


def load_dashboard_page() -> bytes:
    """Keep the presentation layer in its own file while using one port."""
    if DASHBOARD_PAGE.exists():
        return DASHBOARD_PAGE.read_bytes()
    return b"<h1>Dashboard page not found</h1>"


def _frame(payload: bytes, opcode: int = 1) -> bytes:
    size = len(payload)
    if size < 126:
        header = bytes([0x80 | opcode, size])
    elif size < 65536:
        header = bytes([0x80 | opcode, 126]) + size.to_bytes(2, "big")
    else:
        header = bytes([0x80 | opcode, 127]) + size.to_bytes(8, "big")
    return header + payload


class _Client:
    """One slow socket delays only its own bounded writer queue."""

    def __init__(self, connection, on_close) -> None:
        self.connection = connection
        self.on_close = on_close
        self.messages = queue.Queue(maxsize=8)
        self.stopped = threading.Event()
        self.writer = threading.Thread(target=self._write, name="dashboard-client", daemon=True)

    def offer(self, message) -> None:
        if self.stopped.is_set():
            return
        try:
            self.messages.put_nowait(message)
        except queue.Full:
            # Never discard a one-off alarm/reset or block the detector.
            self.close()

    def _write(self) -> None:
        try:
            while not self.stopped.is_set():
                try:
                    message = self.messages.get(timeout=0.1)
                except queue.Empty:
                    continue
                if isinstance(message, bytes):
                    payload = message
                else:
                    event, published_at = message
                    event = dict(event, data_age_ms=max(0, (time.monotonic() - published_at) * 1000))
                    payload = _frame(json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
                self.connection.sendall(payload)
                if payload[0] & 0x0F == 8:
                    break
        except (OSError, ValueError):
            pass
        finally:
            self.close()

    def close(self) -> None:
        if self.stopped.is_set():
            return
        self.stopped.set()
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.on_close(self)

    def read_exact(self, count):
        data = bytearray()
        while len(data) < count and not self.stopped.is_set():
            try:
                part = self.connection.recv(count - len(data))
            except socket.timeout:
                continue
            if not part:
                return None
            data.extend(part)
        return bytes(data) if len(data) == count else None

    def receive(self):
        while not self.stopped.is_set():
            header = self.read_exact(2)
            if header is None:
                return
            opcode, length = header[0] & 0x0F, header[1] & 0x7F
            if not header[1] & 0x80:
                return
            if length >= 126:
                extended = self.read_exact(2 if length == 126 else 8)
                if extended is None:
                    return
                length = int.from_bytes(extended, "big")
            if length > 65536 or (opcode >= 8 and (length > 125 or not header[0] & 0x80)):
                return
            mask = self.read_exact(4)
            payload = self.read_exact(length)
            if mask is None or payload is None:
                return
            payload = bytes(value ^ mask[i % 4] for i, value in enumerate(payload))
            if opcode == 8:
                self.offer(_frame(payload, 8))
                self.stopped.wait(0.2)
                return
            if opcode == 9:
                self.offer(_frame(payload, 10))


class RealtimeWebServer:
    """Serve the dashboard and enqueue events without socket I/O in publish."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        self.clients: set[_Client] = set()
        self._lock = threading.Lock()
        self._latest = None
        self._closed = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                if path == "/ws" and self.headers.get("Upgrade", "").lower() == "websocket":
                    key = self.headers.get("Sec-WebSocket-Key", "")
                    try:
                        valid = len(base64.b64decode(key, validate=True)) == 16
                    except ValueError:
                        valid = False
                    if not valid:
                        self.send_error(400, "Invalid WebSocket key")
                        return
                    accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
                    self.send_response(101, "Switching Protocols")
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.send_header("Sec-WebSocket-Accept", accept)
                    self.end_headers()
                    self.close_connection = True
                    self.connection.settimeout(0.5)
                    client = _Client(self.connection, owner._remove)
                    with owner._lock:
                        if owner._closed:
                            return
                        owner.clients.add(client)
                        if owner._latest is not None:
                            client.offer(owner._latest)
                    client.writer.start()
                    try:
                        client.receive()
                    except OSError:
                        pass
                    finally:
                        client.close()
                        client.writer.join(timeout=1)
                    return
                if path not in ("/", "/index.html"):
                    self.send_error(404)
                    return
                page = load_dashboard_page()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page)

            def log_message(self, *_: Any) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        self.server = Server((host, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, name="radar-websocket", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _remove(self, client):
        with self._lock:
            self.clients.discard(client)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            clients = list(self.clients)
            self.clients.clear()
        for client in clients:
            client.close()
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join(timeout=2)
        self.server.server_close()
        for client in clients:
            if client.writer.is_alive():
                client.writer.join(timeout=1)

    def publish(self, event: dict[str, Any]) -> None:
        message = (dict(event), time.monotonic())
        with self._lock:
            if self._closed:
                return
            self._latest = message
            clients = list(self.clients)
        for client in clients:
            client.offer(message)
