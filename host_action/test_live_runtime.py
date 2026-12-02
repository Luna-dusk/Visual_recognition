"""Check that slow inference cannot throttle reception or preview."""
from collections import deque
from types import SimpleNamespace
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from http_mjpeg import LatestHTTPMJPEGCapture
from live_preview import LivePreview


class FeedCapture:
    def __init__(self, *args, **kwargs):
        self.condition = threading.Condition()
        self.items = deque()
        self.closed = False
        self.connection = SimpleNamespace(sock=SimpleNamespace(shutdown=lambda _: self.release()))

    def feed(self, value):
        with self.condition:
            self.items.append(value)
            self.condition.notify_all()

    def read(self):
        with self.condition:
            if not self.condition.wait_for(lambda: self.items or self.closed, timeout=3):
                raise TimeoutError('test producer did not supply data')
            if self.closed:
                return False, None
            value = self.items.popleft()
            if isinstance(value, Exception):
                raise value
            return True, value

    def release(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


class LiveRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.capture = LatestHTTPMJPEGCapture('http://test/stream', capture_factory=FeedCapture)
        self.addCleanup(self.capture.release)

    def wait_for_count(self, count):
        with self.capture.condition:
            self.assertTrue(self.capture.condition.wait_for(lambda: self.capture.frame_count >= count, timeout=2))

    def test_slow_consumer_gets_latest_frame_and_receive_timestamp(self):
        for value in range(3):
            self.capture.raw.feed(np.full((2, 2, 3), value, np.uint8))
        self.wait_for_count(3)
        ok, frame = self.capture.read()
        self.assertTrue(ok)
        self.assertEqual(int(frame[0, 0, 0]), 2)
        received = self.capture.last_timestamp
        self.capture.raw.feed(np.full((2, 2, 3), 3, np.uint8))
        self.wait_for_count(4)
        self.assertEqual(int(self.capture.read()[1][0, 0, 0]), 3)
        self.assertGreaterEqual(self.capture.last_timestamp, received)
        self.assertEqual(self.capture.consumed, 4)

    def test_receive_failure_is_reported_instead_of_repeating_old_frame(self):
        self.capture.raw.feed(np.zeros((2, 2, 3), np.uint8))
        self.capture.read()
        self.capture.raw.feed(TimeoutError('camera stalled'))
        with self.assertRaisesRegex(TimeoutError, 'camera stalled'):
            self.capture.read()

    def test_stop_unblocks_both_receiver_and_waiting_consumer(self):
        output = []
        consumer = threading.Thread(target=lambda: output.append(self.capture.read()))
        consumer.start()
        self.capture.release()
        consumer.join(timeout=2)
        self.assertFalse(consumer.is_alive())
        self.assertFalse(self.capture.thread.is_alive())
        self.assertEqual(output, [(False, None)])

    def test_reconnect_resumes_with_a_new_frame(self):
        recovered = FeedCapture()
        recovered.feed(np.full((2, 2, 3), 7, np.uint8))
        first = FeedCapture()
        first.feed(TimeoutError('camera stalled'))
        sources = iter((first, recovered))
        capture = LatestHTTPMJPEGCapture('http://test/stream', reconnect=True,
                                         capture_factory=lambda *a, **kw: next(sources))
        self.addCleanup(capture.release)
        with capture.condition:
            self.assertTrue(capture.condition.wait_for(lambda: capture.frame_count == 1, timeout=2))
        self.assertTrue(first.closed)
        self.assertEqual(int(capture.read()[1][0, 0, 0]), 7)
        self.assertIsNone(capture.last_error)

    def test_twenty_fps_preview_continues_during_slow_inference(self):
        preview = LivePreview()
        producer_stop = threading.Event()
        inferences = []

        def produce():
            while not producer_stop.is_set():
                self.capture.raw.feed(np.zeros((2, 2, 3), np.uint8))
                producer_stop.wait(.05)

        def infer():
            try:
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline:
                    self.capture.read()
                    inferences.append(time.monotonic())
                    producer_stop.wait(.3)
            finally:
                producer_stop.set()
                self.capture.release()

        producer = threading.Thread(target=produce)
        producer.start()
        try:
            with patch.object(preview, 'draw', return_value=False), \
                 patch('live_preview.cv2.waitKey', return_value=-1), \
                 patch('live_preview.cv2.destroyAllWindows'):
                preview.run(infer, self.capture)
        finally:
            producer_stop.set()
            producer.join(timeout=2)
        self.assertGreaterEqual(preview.rendered, 20)
        self.assertLessEqual(len(inferences), 7)
        self.assertGreater(preview.rendered, len(inferences) * 3)


if __name__ == '__main__':
    unittest.main()
