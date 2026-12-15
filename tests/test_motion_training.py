"""Checks for recording isolation, capture-time sampling and live integration."""
import unittest
from types import SimpleNamespace

import numpy as np

from resources.motion.preprocessing import MotionSequenceBuilder, PIPELINE_ID
from app.motion_pipeline import MotionRealtimePipeline, extract_per_frame
from tools.train_motion import split_groups


def frame(t):
    return {"timestamp": t, "x_mean": 0.0, "y_mean": 1.0, "y_range": .1,
            "velocity_mean": .1, "velocity_p90": .1, "motion_score": .2,
            "num_points": 2, "distance_mean": 1.0}


class Manager:
    def __init__(self):
        self.motion_detector = SimpleNamespace(metadata={"pipeline_version": PIPELINE_ID})
        self.inputs = []

    def predict(self, mode, value):
        self.inputs.append(value.copy())
        return {"fall": .01, "normal": .95, "sit": .02, "walk": .02}


class MotionTrainingChecks(unittest.TestCase):
    def test_complete_windows_and_no_repeated_output(self):
        builder = MotionSequenceBuilder()
        outputs = []
        for i in range(100):
            outputs.extend(builder.update(frame(i / 20)))
        self.assertEqual(outputs[0]["input"].shape, (25, 46))
        self.assertAlmostEqual(outputs[0]["start"], 0)
        self.assertAlmostEqual(outputs[0]["end"], 3.4)
        self.assertEqual(builder.update(frame(4.95)), [])

    def test_gap_and_backward_clock(self):
        builder = MotionSequenceBuilder()
        for i in range(100):
            builder.update(frame(i / 20))
        self.assertEqual(builder.update(frame(6)), [])
        outputs = []
        for i in range(1, 70):
            outputs.extend(builder.update(frame(6 + i / 20)))
        self.assertAlmostEqual(outputs[0]["start"], 6)
        with self.assertRaises(ValueError):
            builder.update(frame(1))

    def test_invalid_windows_clear_sequence(self):
        builder = MotionSequenceBuilder()
        for i in range(75):
            builder.update(frame(i / 20))
        for i in range(75, 110):
            invalid = frame(i / 20)
            invalid["motion_score"] = 1000
            builder.update(invalid)
        self.assertEqual(len(builder.history), 0)
        self.assertEqual(builder.update(frame(5.5)), [])

    def test_live_matches_offline_even_when_frames_arrive_in_batches(self):
        points = [{"x": .1, "y": 1., "velocity": .1}, {"x": -.1, "y": 1.1, "velocity": .2}]
        offline = MotionSequenceBuilder()
        expected = []
        manager = Manager()
        pipeline = MotionRealtimePipeline(manager)
        for begin in range(0, 110, 7):
            batch_outputs = []
            for i in range(begin, min(110, begin + 7)):
                timestamp = 1000 + i / 20
                batch_outputs.extend(offline.update(extract_per_frame(points, timestamp)))
                pipeline.ingest(points, timestamp)
            result = pipeline.tick()
            if batch_outputs:
                self.assertIsNotNone(result)
                expected.append(batch_outputs[-1]["input"])
            else:
                self.assertIsNone(result)
            self.assertIsNone(pipeline.tick())
        self.assertEqual(len(manager.inputs), len(expected))
        for actual, wanted in zip(manager.inputs, expected):
            np.testing.assert_array_equal(actual, wanted)

    def test_reset_drops_previous_recording_and_pending_input(self):
        manager = Manager()
        pipeline = MotionRealtimePipeline(manager)
        for i in range(100):
            pipeline.ingest([{"x": 0., "y": 1., "velocity": .1}], i / 20)
        pipeline.reset()
        self.assertIsNone(pipeline.tick())
        self.assertEqual(manager.inputs, [])

    def test_warmup_primes_confirmation_and_gap_drops_pending_inference(self):
        manager = Manager()
        pipeline = MotionRealtimePipeline(manager)
        points = [{"x": 0., "y": 1., "velocity": .1}]
        for i in range(68):
            pipeline.ingest(points, i / 20)
        self.assertGreaterEqual(len(pipeline.confirmer.prediction_history), 20)
        self.assertIsNone(pipeline.tick())
        pipeline.ingest(points, 3.4)
        self.assertIsNotNone(pipeline.pending_sample)
        pipeline.ingest(points, 5)
        self.assertIsNone(pipeline.tick())
        self.assertEqual(len(pipeline.confirmer.prediction_history), 0)
        self.assertEqual(manager.inputs, [])

    def test_duplicate_recording_groups_never_cross_splits(self):
        records = []
        for label in ["fall", "normal", "sit", "walk"]:
            for i in range(20):
                record = {"status": "ready", "label": label, "sha256": f"{label}-{i}"}
                records.extend([dict(record), dict(record)])
        result = split_groups(records, 42)
        groups = {}
        for record in result:
            groups.setdefault(record["sha256"], set()).add(record["split"])
        self.assertTrue(all(len(value) == 1 for value in groups.values()))
        self.assertEqual({r["split"] for r in result}, {"train", "validation", "test"})
        other = split_groups([dict(r) for r in records], 42)
        self.assertEqual([r["split"] for r in result], [r["split"] for r in other])
        with self.assertRaises(ValueError):
            split_groups([{"status": "ready", "label": "fall", "sha256": "same"},
                          {"status": "ready", "label": "sit", "sha256": "same"}], 42)


if __name__ == "__main__":
    unittest.main()
