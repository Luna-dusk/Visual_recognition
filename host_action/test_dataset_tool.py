import argparse
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import dataset_tool as tool


def part(jpeg=b'\xff\xd8test\xff\xd9'):
    return (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
            + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')


def thermal():
    return {'width': 32, 'height': 24, 'sequence': 1, 'age_ms': 5,
            'sensor_temperature': 31.2, 'temperatures': [-2.4] * 768}


class DatasetTests(unittest.TestCase):
    def test_consecutive_jpegs_preserve_original_bytes(self):
        source = BytesIO(part() + part(b'\xff\xd8next\xff\xd9'))
        self.assertEqual(tool.read_jpeg(source, b'--frame'), b'\xff\xd8test\xff\xd9')
        self.assertEqual(tool.read_jpeg(source, b'--frame'), b'\xff\xd8next\xff\xd9')

    def test_truncated_jpeg_rejected(self):
        with self.assertRaises(EOFError):
            tool.read_jpeg(BytesIO(part()[:-5]), b'--frame')

    def test_oversize_and_duplicate_headers_rejected(self):
        for data in (part().replace(b'Length: 8', b'Length: 9999999'),
                     part().replace(b'\r\n\r\n', b'\r\nContent-Length: 8\r\n\r\n')):
            with self.assertRaises(ValueError):
                tool.read_jpeg(BytesIO(data), b'--frame')

    def test_temperature_shape_and_finite_values(self):
        tool.validate_thermal(thermal())
        for invalid in (thermal() | {'temperatures': [0] * 767},
                        thermal() | {'sensor_temperature': float('nan')},
                        thermal() | {'sequence': None}, thermal() | {'age_ms': -1}):
            with self.assertRaises(ValueError):
                tool.validate_thermal(invalid)

    def test_board_urls(self):
        self.assertEqual(tool.board_address('http://192.168.1.123'), ('192.168.1.123', 80))
        for value in ('https://192.168.1.123', 'http://user:pass@host', 'http://host/stream'):
            with self.assertRaises(ValueError):
                tool.board_address(value)

    def test_duplicate_thermal_frames_and_failure_are_recorded(self):
        stop = threading.Event()
        responses = iter([thermal(), thermal(), ValueError('HTTP 503')])
        def fetch(*args):
            value = next(responses)
            if isinstance(value, Exception):
                stop.set()
                raise value
            return value
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = {'frames': 0, 'errors': 0, 'duplicate_responses': 0, 'sequence_resets': 0}
            with patch.object(tool, 'get_json', side_effect=fetch):
                tool.thermal_worker('host', 80, root, time.monotonic(),
                                    argparse.Namespace(timeout=1, thermal_hz=10000), stop, summary)
            saved = [json.loads(line) for line in (root / 'thermal.jsonl').read_text().splitlines()]
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]['frame']['temperatures'][0], -2.4)
            self.assertEqual(summary['errors'], 1)
            self.assertEqual(summary['duplicate_responses'], 1)

    def test_capture_failure_keeps_existing_rgb_and_failed_metadata(self):
        class Response(BytesIO):
            status = 200
            def getheader(self, name):
                return 'multipart/x-mixed-replace; boundary=frame'
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(board='http://host', stream_port=81, timeout=1,
                                      output=Path(directory), subject='p01', session='day01',
                                      action='falling', seconds=10, no_thermal=True,
                                      scene='test', distance_m=None)
            with patch.object(tool.http.client, 'HTTPConnection') as connection:
                connection.return_value.getresponse.return_value = Response(part())
                self.assertEqual(tool.record(args), 1)
            clip = next((Path(directory) / 'p01' / 'day01').iterdir())
            metadata = json.loads((clip / 'metadata.json').read_text())
            self.assertEqual(metadata['status'], 'failed')
            self.assertEqual(metadata['rgb_frames'], 1)
            self.assertEqual((clip / 'rgb/000000.jpg').read_bytes(), b'\xff\xd8test\xff\xd9')
            self.assertEqual(json.loads((clip / 'annotations.json').read_text())['segments'], [])

    def test_labels_reject_overlap_and_conflicting_presence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'rgb.jsonl').write_text(json.dumps({'received_s': 20}) + '\n')
            tool.dump(root / 'annotations.json', {'reviewed': False, 'segments': []})
            args = argparse.Namespace(clip=root, start=2, end=10, action='standing_still',
                                      rgb_presence='present', thermal_presence='unknown', note='')
            self.assertEqual(tool.label(args), 0)
            with self.assertRaises(ValueError):
                tool.label(args)
            args.start, args.end, args.rgb_presence = 11, 18, 'absent'
            with self.assertRaises(ValueError):
                tool.label(args)


if __name__ == '__main__':
    unittest.main()
