#!/usr/bin/env python3
"""Run the experimental pose/temporal baseline on a video or explicit camera URL.

The first checkpoint has poor validation results. Outputs are for inspection,
not a validated camera or rescue system. Unknown thresholds are uncalibrated.
"""

import argparse
from collections import deque
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from action_baseline import ActionNet, SAMPLE_HZ, body_only, pose_features, windows_for_segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Video file or explicitly supplied HTTP/MJPEG URL')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--jsonl', type=Path, required=True, help='New output file; existing results are not overwritten')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threshold', type=float, default=.7)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error('threshold must be between 0 and 1')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    device = torch.device(args.device)
    classifier = ActionNet(len(checkpoint['labels'])).to(device)
    classifier.load_state_dict(checkpoint['state_dict'])
    classifier.eval()
    steps = int(checkpoint.get('window', 20))
    if checkpoint.get('sample_hz', SAMPLE_HZ) != SAMPLE_HZ:
        raise ValueError('Checkpoint sampling frequency is incompatible')
    duration = (steps - 1) / SAMPLE_HZ
    pose = YOLO(str(Path(__file__).parent / 'weights/yolo26n-pose.pt'))
    remote = args.source.startswith(('http://', 'https://', 'rtsp://'))
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise ValueError('Cannot open source')
    print('Experimental RGB action model; see its training report before use.', flush=True)
    args.jsonl.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    times, values = deque(maxlen=steps+12), deque(maxlen=steps+12)
    previous = None
    next_sample = 0
    next_prediction = 0
    produced = 0
    try:
        with args.jsonl.open('x', encoding='utf-8') as output:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                timestamp = time.monotonic() - started if remote else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if timestamp + 1e-6 < next_sample:
                    continue
                while next_sample <= timestamp + 1e-6:
                    next_sample += 1 / SAMPLE_HZ
                factor = min(1, 1280 / max(image.shape[:2]))
                if factor < 1:
                    image = cv2.resize(image, (round(image.shape[1] * factor), round(image.shape[0] * factor)))
                result = pose.predict(image, device=args.device, imgsz=640, conf=.25,
                                      rect=checkpoint.get('pose_rect', True), verbose=False)[0]
                feature, previous = pose_features(result, previous)
                times.append(timestamp)
                values.append(feature)
                state = 'warming_up'
                confidence = None
                if timestamp >= duration and timestamp >= next_prediction:
                    next_prediction = timestamp + .2
                    candidates = windows_for_segment(np.array(times), np.array(values), timestamp - duration,
                                                     timestamp, window_steps=steps)
                    raw_label = None
                    if candidates:
                        window = candidates[0][1]
                        if checkpoint.get('feature_mode') == 'body_only':
                            window = body_only(window)
                        with torch.no_grad():
                            probability = classifier(torch.from_numpy(window)[None].to(device)).softmax(dim=1)[0]
                        index = int(probability.argmax())
                        confidence = float(probability[index])
                        raw_label = checkpoint['labels'][index]
                        state = raw_label if confidence >= args.threshold else 'unknown_low_confidence'
                    else:
                        state = 'unknown_insufficient_pose'
                    record = {'time_s': timestamp, 'prediction': state, 'raw_label': raw_label,
                              'uncalibrated_softmax': confidence, 'experimental': True}
                    output.write(json.dumps(record) + '\n')
                    produced += 1
                if args.show:
                    preview = result.plot()
                    cv2.putText(preview, f'EXPERIMENTAL {state}', (8, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
                    cv2.imshow('Experimental RGB action', preview)
                    if cv2.waitKey(1) & 0xff == ord('q'):
                        break
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
    print(f'Saved {produced} experimental predictions: {args.jsonl}')


if __name__ == '__main__':
    main()
