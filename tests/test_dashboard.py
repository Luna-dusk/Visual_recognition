"""Dashboard transport and stale-result regression checks."""
import json
import os
import threading
import time
import unittest
from urllib.request import urlopen

from app.websocket_server import RealtimeWebServer, _Client, _frame


class FakeSocket:
    def __init__(self, slow=False):
        self.slow = slow
        self.entered = threading.Event()
        self.release = threading.Event()
        self.sent = threading.Event()
        self.messages = []

    def sendall(self, value):
        self.entered.set()
        if self.slow:
            self.release.wait(2)
        self.messages.append(value)
        self.sent.set()

    def shutdown(self, _):
        self.release.set()


class DashboardTransportChecks(unittest.TestCase):
    def test_slow_client_cannot_block_publish_or_other_clients(self):
        server = RealtimeWebServer("127.0.0.1", 0)
        slow_socket, healthy_socket = FakeSocket(True), FakeSocket()
        slow, healthy = [_Client(s, server._remove) for s in [slow_socket, healthy_socket]]
        server.clients.update([slow, healthy])
        slow.writer.start()
        healthy.writer.start()
        try:
            server.publish({"status": "NORMAL_PERSON"})
            self.assertTrue(slow_socket.entered.wait(1))
            self.assertTrue(healthy_socket.sent.wait(1))
            healthy_socket.sent.clear()
            finished = threading.Event()
            thread = threading.Thread(target=lambda: (server.publish({"status": "FALL_PERSON"}), finished.set()))
            thread.start()
            self.assertTrue(finished.wait(.2), "publish blocked on a slow client")
            self.assertFalse(slow_socket.release.is_set())
            self.assertTrue(healthy_socket.sent.wait(1))
            thread.join(1)
        finally:
            server.close()
        self.assertFalse(slow.writer.is_alive())
        self.assertFalse(healthy.writer.is_alive())

    def test_queue_overflow_disconnects_client_without_losing_controls_silently(self):
        connection = FakeSocket()
        closed = []
        client = _Client(connection, closed.append)
        for i in range(9):
            client.offer(({"status": str(i)}, time.monotonic()))
        self.assertTrue(client.stopped.is_set())
        self.assertEqual(closed, [client])
        self.assertEqual(client.messages.qsize(), 8)

    def test_websocket_large_frame_header(self):
        for size in [0, 125, 126, 65535, 65536]:
            frame = _frame(b"x" * size)
            if size < 126:
                self.assertEqual(frame[1], size)
            else:
                length = 2 if size < 65536 else 8
                self.assertEqual(int.from_bytes(frame[2:2 + length], "big"), size)

    def test_http_and_live_websocket_cached_age_ping_and_reset(self):
        try:
            from websockets.sync.client import connect
        except ImportError:
            self.skipTest("websockets is required for the integration check")
        server = RealtimeWebServer("127.0.0.1", 0)
        server.start()
        port = server.server.server_address[1]
        server._latest = ({"mode": "motion", "status": "FALL_PERSON", "paused": True}, time.monotonic() - 6)
        try:
            with urlopen(f"http://127.0.0.1:{port}/", timeout=2) as response:
                self.assertIn(b'content="same-origin"', response.read())
            with connect(f"ws://127.0.0.1:{port}/ws", open_timeout=2, close_timeout=1, proxy=None) as client:
                cached = json.loads(client.recv(timeout=2))
                self.assertGreater(cached["data_age_ms"], 5000)
                self.assertTrue(cached["paused"])
                pong = client.ping(b"dashboard")
                self.assertTrue(pong.wait(2))
                server.publish({"kind": "alarm_reset", "mode": "motion"})
                self.assertEqual(json.loads(client.recv(timeout=2))["kind"], "alarm_reset")
        finally:
            server.close()


HAS_QT = False
# GUI initialization may display a native modal error on Windows when a Qt
# platform plugin is unavailable. Never launch it in ordinary test discovery.
if os.environ.get("RUN_DESKTOP_GUI_TESTS") == "1":
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        from gui.main_window import DashboardBridge, MainWindow
        HAS_QT = True
    except ImportError:
        pass


@unittest.skipUnless(HAS_QT, "Desktop GUI tests are opt-in (RUN_DESKTOP_GUI_TESTS=1)")
class DesktopFreshnessChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.bridge = DashboardBridge()
        self.window = MainWindow(self.bridge)

    def tearDown(self):
        self.window.timer.stop()
        self.window._alarm_timer.stop()
        self.window.close()

    def result(self, status="ACTIVE_PERSON"):
        self.bridge.publish("motion", {"walk": .9, "sit": .05, "fall": .05}, {"status": status})
        self.window._consume_events()

    def test_result_expires_and_fresh_result_recovers(self):
        self.result()
        self.window._last_result_at = time.monotonic() - 6
        self.window._consume_events()
        self.assertIn("过期", self.window.state_value.text())
        self.assertEqual(self.window.walk_value.text(), "--")
        self.result()
        self.assertEqual(self.window.state_value.text(), "活动人员")
        self.assertNotEqual(self.window.walk_value.text(), "--")

    def test_stale_alarm_remains_until_runtime_reset(self):
        self.result("FALL_PERSON")
        self.window._last_result_at = time.monotonic() - 6
        self.window._consume_events()
        self.assertTrue(self.window._alarm_active)
        self.assertIn("历史告警", self.window.state_value.text())
        self.assertTrue(self.window.resume_button.isEnabled())
        self.bridge.publish_alarm_reset()
        self.window._consume_events()
        self.assertFalse(self.window._alarm_active)

    def test_queue_delay_is_not_mistaken_for_fresh_evidence(self):
        self.bridge._events.put_nowait({"kind": "result", "mode": "motion", "model_result": {"walk": .9},
                                       "parsed_result": {"status": "ACTIVE_PERSON"}, "produced_at": time.monotonic() - 7})
        self.window._consume_events()
        self.assertIn("过期", self.window.state_value.text())

    def test_mode_change_clears_previous_metrics(self):
        self.result()
        self.bridge.publish_mode_change("breathing", "正在采集，等待判定")
        self.window._consume_events()
        self.assertEqual(self.window.walk_value.text(), "--")
        self.assertIsNone(self.window._last_result_at)
        self.assertIn("采集", self.window.state_value.text())


if __name__ == "__main__":
    unittest.main()
