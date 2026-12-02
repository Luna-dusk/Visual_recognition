#!/usr/bin/env python3
"""Extract frozen YOLO Pose features from curated source-video intervals."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from action_baseline import SAMPLE_HZ, pose_features, windows_for_segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    specification = json.loads(args.manifest.read_text(encoding='utf-8'))
    model_path = Path(__file__).parent / 'weights/yolo26n-pose.pt'
    if not model_path.is_file():
        parser.error('Local pretrained pose weights are required')
    model = YOLO(str(model_path))
    clips = []
    for item in specification['clips']:
        cap = cv2.VideoCapture(item['source'])
        if not cap.isOpened():
            raise ValueError(f'Cannot open {item["source"]}')
        values, times, counts = [], [], []
        next_time = 0
        previous = None
        last_time = None
        while True:
            ok, image = cap.read()
            if not ok:
                break
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if last_time is not None and timestamp < last_time:
                raise ValueError(f'Nonmonotonic timestamps: {item["id"]}')
            last_time = timestamp
            if timestamp + 1e-6 < next_time:
                continue
            while next_time <= timestamp + 1e-6:
                next_time += 1 / SAMPLE_HZ
            # Limit memory while retaining aspect ratio and using consistent coordinates.
            factor = min(1, 1280 / max(image.shape[:2]))
            if factor < 1:
                image = cv2.resize(image, (round(image.shape[1] * factor),
                                           round(image.shape[0] * factor)))
            prediction = model.predict(image, device=args.device, imgsz=640,
                                       conf=.25, verbose=False)[0]
            feature, previous = pose_features(prediction, previous)
            values.append(feature)
            times.append(timestamp)
            counts.append(len(prediction.boxes))
        cap.release()
        times = np.array(times, dtype=np.float64)
        values = np.array(values, dtype=np.float32)
        np.savez_compressed(args.output / f'{item["id"]}.npz', time_s=times,
                            features=values, detected_people=np.array(counts))
        windows = []
        for segment in item['segments']:
            for start, window in windows_for_segment(times, values, segment['start_s'], segment['end_s']):
                windows.append({'start_s': start, 'label': segment['label']})
        record = item | {'sampled_frames': len(times),
                         'accepted_person_frames': int(values[:, 55].sum()),
                         'usable_windows': windows}
        clips.append(record)
        (args.output / 'prepared.json').write_text(json.dumps(clips, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({key: record[key] for key in ('id', 'split', 'sampled_frames',
                                                       'accepted_person_frames')} |
                         {'windows': len(windows)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
