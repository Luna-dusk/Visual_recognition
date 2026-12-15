"""Field-side forwarder: push runtime detection events to the cloud gateway.

Run alongside main.py on the field computer.  It connects to the local radar
runtime's WebSocket (ws://127.0.0.1:8765/ws), reads every event the local
dashboard would see, and POSTs each event to the cloud gateway's /ingest
endpoint so remote viewers see live results.

Usage (field computer):
    python tools/forward_to_cloud.py --cloud http://121.36.28.179:8765 \
        --token <same-secret-as-ECS>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import socket
import struct
import time
import urllib.request

LOCAL_WS_HOST = "127.0.0.1"
LOCAL_WS_PORT = 8765


def ws_handshake(sock: socket.socket, host: str, port: int) -> bytes:
    key = base64.b64encode(os.urandom(16)).decode()
    request = (
        f"GET /ws HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    sock.sendall(request.encode())
    response = b""
    while b"\r\n\r\n" not in response:
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("handshake closed")
        response += chunk
    head, _, rest = response.partition(b"\r\n\r\n")
    if b"101" not in head.split(b"\r\n")[0]:
        raise ConnectionError(f"handshake rejected: {head[:120]!r}")
    return rest


def read_ws_frame(sock: socket.socket, buf: bytes) -> tuple[bytes, bytes]:
    """Return (payload, remaining buffer); blocks until a full frame arrives."""
    def need(n: int) -> bytes:
        nonlocal buf
        while len(buf) < n:
            chunk = sock.recv(4096)
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        result, buf = buf[:n], buf[n:]
        return result

    header = need(2)
    opcode = header[0] & 0x0F
    length = header[1] & 0x7F
    if length == 126:
        length = struct.unpack(">H", need(2))[0]
    elif length == 127:
        length = struct.unpack(">Q", need(8))[0]
    payload = need(length)
    if opcode == 8:
        raise ConnectionError("server closed")
    if opcode in (9, 10):  # ping/pong control frames: skip
        return None, buf
    return payload, buf


def forward(events_target: str, token: str) -> None:
    consecutive_failures = 0
    while True:
        try:
            sock = socket.create_connection((LOCAL_WS_HOST, LOCAL_WS_PORT), timeout=10)
            rest = ws_handshake(sock, LOCAL_WS_HOST, LOCAL_WS_PORT)
            print(f"connected to local ws:{LOCAL_WS_PORT}", flush=True)
            consecutive_failures = 0
            buf = rest
            while True:
                payload, buf = read_ws_frame(sock, buf)
                if payload is None:
                    continue
                try:
                    event = json.loads(payload.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    continue
                data = json.dumps(event, ensure_ascii=False).encode("utf-8")
                request = urllib.request.Request(
                    events_target + "/ingest",
                    data=data,
                    headers={"Content-Type": "application/json",
                             "X-Auth-Token": token},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=10) as resp:
                        resp.read()
                except OSError as exc:
                    print(f"push failed: {exc}", flush=True)
                    time.sleep(2.0)
        except OSError as exc:
            consecutive_failures += 1
            wait = min(2.0 * consecutive_failures, 30.0)
            print(f"local ws unavailable ({exc}); retry in {wait:.0f}s", flush=True)
            time.sleep(wait)
        finally:
            try:
                sock.close()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", required=True,
                        help="Cloud gateway base URL, e.g. http://121.36.28.179:8765")
    parser.add_argument("--token", required=True,
                        help="Shared secret configured on the cloud gateway")
    args = parser.parse_args()
    target = args.cloud.rstrip("/")
    print(f"forwarding local ws:{LOCAL_WS_PORT} -> {target}/ingest", flush=True)
    forward(target, args.token)


if __name__ == "__main__":
    main()
