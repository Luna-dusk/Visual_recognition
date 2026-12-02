"""Main-thread preview independent of receiver and neural inference cadence."""
from collections import deque
import copy
import threading
import time

import cv2


class LivePreview:
    def __init__(self):
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.row = None
        self.render_times = deque(maxlen=120)
        self.rendered = 0
        self.fps = 0.

    def publish(self, row):
        with self.lock:
            self.row = copy.deepcopy(row)

    def draw(self, image, row, receive_fps, frame_age):
        scale = max(1., 800 / image.shape[1])
        preview = cv2.resize(image, None, fx=scale, fy=scale) if scale > 1 else image.copy()
        scene = row.get('scene_action', {}) if row else {}
        scene_age = time.monotonic() - row['published_monotonic'] if row else float('inf')
        stale = frame_age > .5 or scene_age > 1.
        label = 'unknown_waiting' if stale else scene.get('label', 'unknown_waiting')
        raw = None if stale else scene.get('raw_label')
        detections = [] if stale else row.get('static_detections', [])
        lines = [f'RECEIVE: {receive_fps:.1f} FPS | PREVIEW: {self.fps:.1f} FPS',
                 'SCENE: ' + label, 'RAW: ' + str(raw),
                 'YOLO STATIC: ' + (', '.join(d['label'] for d in detections) or 'no current detection'),
                 f'Frame age: {frame_age:.2f}s | Q / ESC: stop']
        if not stale and row and 'static_detections' not in row:
            detections = [{'box': p['box'], 'label': p['posture']['label']} for p in row['people']]
        for detection in detections:
            x1, y1, x2, y2 = (int(v * scale) for v in detection['box'])
            cv2.rectangle(preview, (x1, y1), (x2, y2), (70, 220, 70), 2)
            cv2.putText(preview, detection['label'], (max(0, x1), max(155, y1)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (70, 220, 70), 1)
        for index, text in enumerate(lines):
            position = (10, 25 + index * 25)
            cv2.putText(preview, text, position, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3)
            cv2.putText(preview, text, position, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1)
        cv2.imshow('Experimental tracked action recognition', preview)
        return cv2.waitKey(1) & 0xff in (27, ord('q'), ord('Q'))

    def run(self, infer, capture):
        errors = []

        def work():
            try:
                infer()
            except Exception as error:
                if not self.stop.is_set():
                    errors.append(error)

        worker = threading.Thread(target=work, name='esp32-inference', daemon=True)
        worker.start()
        last_sequence = None
        stale_drawn = False
        try:
            while worker.is_alive() and not self.stop.is_set():
                latest = capture.peek()
                if latest is not None:
                    sequence, received, image = latest
                    now = time.monotonic()
                    stale = now - received > .5
                    if sequence != last_sequence or (stale and not stale_drawn):
                        if sequence != last_sequence:
                            self.render_times.append(now)
                            times = [t for t in self.render_times if t >= now - 3.]
                            self.fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.
                            self.rendered += 1
                        with self.lock:
                            row = self.row
                        if self.draw(image, row, capture.receive_fps(), now - received):
                            self.stop.set()
                        last_sequence, stale_drawn = sequence, stale
                    elif cv2.waitKey(1) & 0xff in (27, ord('q'), ord('Q')):
                        self.stop.set()
                self.stop.wait(.005)
        finally:
            self.stop.set()
            capture.release()
            worker.join(timeout=10)
            cv2.destroyAllWindows()
        if worker.is_alive():
            raise RuntimeError('Inference worker did not stop')
        if errors:
            raise errors[0]
