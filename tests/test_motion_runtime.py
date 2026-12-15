"""Regression tests for motion runtime defects found during code review."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.fall_confirmation import FallConfirmation
from app.motion_pipeline import MotionRealtimePipeline, extract_per_frame
from resources.motion.feature_utils import extract_window_features
from app.state_machine import DetectionStateMachine


class Manager:
    def __init__(self):
        self.motion_detector = SimpleNamespace(metadata={})
        self.calls = 0

    def predict(self, mode, value):
        self.calls += 1
        return {"fall": .01, "normal": .95, "sit": .02, "walk": .02}


class MotionRuntimeChecks(unittest.TestCase):
    def test_gap_does_not_count_as_continuous_stillness(self):
        state = DetectionStateMachine(stillness_seconds=1.)
        result = {"normal": 1.}
        state.update_motion(result, True, 0.)
        state.update_motion(result, True, .4)
        status = state.update_motion(result, True, 2.)
        self.assertEqual(status["transition"], "stillness_started")
        self.assertEqual(state.update_motion(result, True, 2.)["transition"], "ignored_stale_motion_result")
        for timestamp in [2.4, 2.8, 3.2]:
            status = state.update_motion(result, True, timestamp)
        self.assertEqual(status["transition"], "entered_breathing_mode")

    def test_radial_velocity_is_not_vertical_and_features_are_preserved(self):
        points = [{"x": .1, "y": 1., "velocity": .8}, {"x": -.1, "y": 1.2, "velocity": .9}]
        corrected = extract_per_frame(points, 0.)
        self.assertAlmostEqual(corrected["radial_velocity_mean"], .85)
        self.assertEqual(corrected["velocity_y_mean"], 0.)
        self.assertFalse(corrected["vertical_velocity_available"])
        old = dict(corrected, velocity_y_mean=.85, velocity_y_p90=.9)
        self.assertEqual(extract_window_features([old, old]), extract_window_features([corrected, corrected]))
        for point in points:
            point["vertical_velocity"] = .3
        available = extract_per_frame(points, .1)
        self.assertAlmostEqual(available["velocity_y_mean"], .3)
        self.assertTrue(available["vertical_velocity_available"])

    def test_legacy_does_not_infer_repeated_frames_or_bridge_gaps(self):
        manager = Manager()
        pipeline = MotionRealtimePipeline(manager)
        points = [{"x": 0., "y": 1., "velocity": .1}]
        for i in range(40):
            pipeline.ingest(points, i * .1)
            pipeline.tick(now=i * .1)
        before = manager.calls
        self.assertGreater(before, 0)
        history = len(pipeline.window_history)
        for i in range(100):
            self.assertIsNone(pipeline.tick(now=4 + i * .1))
        self.assertEqual(manager.calls, before)
        self.assertEqual(len(pipeline.window_history), history)
        pipeline.ingest(points, 20.)
        self.assertIsNone(pipeline.tick(now=20.))
        self.assertEqual(len(pipeline.window_history), 0)

    def test_post_fall_stillness_can_confirm_and_alerts_once(self):
        detector = FallConfirmation()
        for i in range(10):
            detector.update("unknown", 0., 1., timestamp=i * .1)
        first = detector.update("fall", .9, 1., timestamp=1.)
        second = detector.update("fall", .9, 1., timestamp=1.1)
        self.assertFalse(first["confirmed"])
        self.assertEqual(second["state"], detector.FALL_SUSPECT)
        alerts = []
        for i in range(12, 26):
            result = detector.update("normal", .9, .01, timestamp=i * .1)
            if result["confirmed"]:
                alerts.append(result)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["reason"], "confirmed:post_fall_still")
        self.assertGreaterEqual(alerts[0]["debug"]["evidence_timestamp"] - 1.1, 1.)

    def test_suspected_fall_is_cancelled_by_walking(self):
        detector = FallConfirmation()
        for i in range(10):
            detector.update("unknown", 0., 1., timestamp=i * .1)
        detector.update("fall", .9, 1., timestamp=1.)
        detector.update("fall", .9, 1., timestamp=1.1)
        detector.update("walk", .9, 1., timestamp=1.2)
        result = detector.update("walk", .9, 1., timestamp=1.3)
        self.assertEqual(result["state"], detector.WALK)
        self.assertFalse(result["confirmed"])

    def test_capture_time_drives_expiration_and_validates_clock(self):
        detector = FallConfirmation()
        with patch("app.fall_confirmation.time.time", side_effect=AssertionError("Wall clock must not be used")):
            detector.update("sit", .9, timestamp=1000.)
            result = detector.update("normal", .9, timestamp=1005.)
        self.assertFalse(result["debug"]["is_locked"])
        self.assertEqual(result["debug"]["history_count_2s"], 1)
        with self.assertRaises(ValueError):
            detector.update("normal", .9, timestamp=1005.)
        with self.assertRaises(ValueError):
            detector.update("normal", .9, timestamp=999.)
        with self.assertRaises(ValueError):
            detector.update("normal", .9, timestamp=float("nan"))


if __name__ == "__main__":
    unittest.main()
