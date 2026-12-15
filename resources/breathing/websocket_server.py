"""Dependency-free WebSocket publisher and rich mobile dashboard host."""
from __future__ import annotations

import base64
import hashlib
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[1]
DASHBOARD_PAGE = PROJECT_DIR / "web_dashboard" / "index.html"


def load_dashboard_page() -> bytes:
    """Keep the presentation layer in its own file while using one port."""
    if DASHBOARD_PAGE.exists():
        return DASHBOARD_PAGE.read_bytes()
    return b"<h1>Dashboard page not found</h1>"


class RealtimeWebServer:
    """Serve the dashboard and push detection events via ``/ws``."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        self.clients: set[socket.socket] = set()
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/ws" and self.headers.get("Upgrade", "").lower() == "websocket":
                    key = self.headers.get("Sec-WebSocket-Key", "")
                    accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
                    self.send_response(101, "Switching Protocols")
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.send_header("Sec-WebSocket-Accept", accept)
                    self.end_headers()
                    with owner._lock:
                        owner.clients.add(self.connection)
                    try:
                        while self.connection.recv(2):
                            pass
                    except OSError:
                        pass
                    finally:
                        with owner._lock:
                            owner.clients.discard(self.connection)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(load_dashboard_page())

            def log_message(self, *_: Any) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        self.server = Server((host, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, name="radar-websocket", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        with self._lock:
            clients, self.clients = list(self.clients), set()
        for client in clients:
            try:
                client.shutdown(socket.SHUT_RDWR)
                client.close()
            except OSError:
                pass
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def publish(self, event: dict[str, Any]) -> None:
        payload = json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(payload) < 126:
            header = bytes([0x81, len(payload)])
        else:
            header = bytes([0x81, 126]) + len(payload).to_bytes(2, "big")
        with self._lock:
            clients = list(self.clients)
        for client in clients:
            try:
                client.sendall(header + payload)
            except OSError:
                with self._lock:
                    self.clients.discard(client)
