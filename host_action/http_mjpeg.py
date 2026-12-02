"""Read bounded ESP32 MJPEG parts without FFmpeg HTTP demux buffering."""
import http.client
from collections import deque
import socket
import threading
import time
from urllib.parse import urlsplit

import cv2
import numpy as np

from dataset_tool import boundary_from, read_jpeg


class HTTPMJPEGCapture:
    def __init__(self, url, timeout=5):
        parts = urlsplit(url)
        connection_type = http.client.HTTPSConnection if parts.scheme == 'https' else http.client.HTTPConnection
        self.connection = connection_type(parts.hostname, parts.port, timeout=timeout)
        self.response = None
        try:
            path = parts.path or '/'
            if parts.query:
                path += '?' + parts.query
            self.connection.request('GET', path, headers={'Cache-Control': 'no-cache'})
            self.response = self.connection.getresponse()
            if self.response.status != 200:
                raise ValueError(f'Camera stream HTTP {self.response.status}')
            self.boundary = boundary_from(self.response.getheader('Content-Type'))
        except Exception:
            self.release()
            raise

    def isOpened(self):
        return self.response is not None

    def read(self):
        jpeg = read_jpeg(self.response, self.boundary)
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('Complete MJPEG part could not be decoded')
        self.last_jpeg = jpeg
        return True, frame

    def release(self):
        if self.response is not None:
            self.response.close()
            self.response = None
        self.connection.close()


class LatestHTTPMJPEGCapture:
    """Drain the camera continuously; slow inference only skips old frames."""
    def __init__(self, url, timeout=5, capture_factory=HTTPMJPEGCapture, reconnect=False):
        self.raw = capture_factory(url, timeout=timeout)
        self.url, self.timeout, self.factory, self.reconnect = url, timeout, capture_factory, reconnect
        self.started = time.monotonic()
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.latest = None
        self.latest_jpeg = None
        self.frame_count = self.consumed = 0
        self.last_timestamp = None
        self.times = deque(maxlen=120)
        self.error = None
        self.last_error = None
        self.thread = threading.Thread(target=self._receive, name='esp32-receiver', daemon=True)
        self.thread.start()

    def _receive(self):
        try:
            while not self.stopped.is_set():
                try:
                    if self.raw is None:
                        self.raw = self.factory(self.url, timeout=self.timeout)
                    ok, frame = self.raw.read()
                    if not ok:
                        raise EOFError('Camera stream ended')
                except Exception as error:
                    if not self.reconnect or self.stopped.is_set():
                        raise
                    self.last_error = str(error)
                    if self.raw is not None:
                        self.raw.release()
                        self.raw = None
                    self.stopped.wait(.7)
                    continue
                timestamp = time.monotonic()
                with self.condition:
                    self.last_error = None
                    self.frame_count += 1
                    self.latest = (self.frame_count, timestamp, frame)
                    self.latest_jpeg = getattr(self.raw, 'last_jpeg', None)
                    self.times.append(timestamp)
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                if not self.stopped.is_set():
                    self.error = error
                self.condition.notify_all()

    def isOpened(self):
        return not self.stopped.is_set()

    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.stopped.is_set() or self.error is not None or
                                     (self.latest is not None and self.latest[0] > self.consumed))
            if self.stopped.is_set():
                return False, None
            if self.error is not None:
                raise self.error
            self.consumed, self.last_timestamp, frame = self.latest
            return True, frame

    def peek(self):
        with self.condition:
            return self.latest

    def receive_fps(self):
        with self.condition:
            times = [t for t in self.times if t >= time.monotonic() - 3.]
        return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.

    def release(self):
        if self.stopped.is_set():
            return
        self.stopped.set()
        with self.condition:
            self.condition.notify_all()
        # Interrupt a blocked receive before closing HTTPResponse's buffer.
        sock = getattr(getattr(self.raw, 'connection', None), 'sock', None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.thread.join(timeout=max(6, self.timeout + 1))
        if self.thread.is_alive():
            raise RuntimeError('Camera receiver did not stop after socket shutdown')
        if self.raw is not None:
            self.raw.release()
