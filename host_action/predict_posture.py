#!/usr/bin/env python3
"""Run experimental static posture recognition on an explicit image/video source."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

from action_baseline import pose_features
from static_posture import load_posture_model, static_features


def predict_frame(image, pose, classifier, checkpoint, device, threshold):
    result = pose.predict(image, device=device, imgsz=checkpoint['pose_imgsz'],
                          conf=checkpoint['pose_box_confidence'], verbose=False)[0]
    feature, _ = pose_features(result, None)
    record = {'prediction': 'unknown_insufficient_pose', 'raw_label': None,
              'uncalibrated_softmax': None, 'detected_people': len(result.boxes),
              'experimental': True, 'task': 'static_posture'}
    if feature[55]:
        with torch.no_grad():
            scores = classifier(torch.from_numpy(static_features(feature))[None].to(device)).softmax(1)[0].cpu().numpy()
        index = int(scores.argmax())
        record.update({'raw_label': checkpoint['labels'][index], 'uncalibrated_softmax': float(scores[index]),
                       'prediction': checkpoint['labels'][index] if scores[index] >= threshold else 'unknown_low_confidence'})
    return record, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Image/video file or explicitly supplied camera URL')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--jsonl', type=Path, required=True, help='New output file; never overwrites')
    parser.add_argument('--preview', type=Path, help='Save annotated preview for an image source only')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--sample-hz', type=float, default=4)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    classifier, checkpoint = load_posture_model(args.checkpoint, args.device)
    threshold = checkpoint['threshold'] if args.threshold is None else args.threshold
    if not 0 <= threshold <= 1 or args.sample_hz <= 0:
        parser.error('Invalid threshold or sample rate')
    if args.jsonl.exists() or (args.preview and args.preview.exists()):
        parser.error('Output already exists; select new file names')
    path = Path(args.source)
    is_image = path.is_file() and path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'}
    if args.preview and not is_image:
        parser.error('--preview applies only to an image source')
    pose_path = Path(__file__).parent / 'weights' / checkpoint['pose_model']
    pose = YOLO(str(pose_path))
    print('Experimental static posture model: six known postures; no fall or motion recognition. Softmax is uncalibrated.', flush=True)
    args.jsonl.parent.mkdir(parents=True, exist_ok=True)
    if is_image:
        with Image.open(path) as im:
            image = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert('RGB')), cv2.COLOR_RGB2BGR)
        record, result = predict_frame(image, pose, classifier, checkpoint, args.device, threshold)
        record['source'] = args.source
        with args.jsonl.open('x', encoding='utf-8') as output:
            output.write(json.dumps(record, ensure_ascii=False)+'\n')
        if args.preview:
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            preview = result.plot()
            cv2.putText(preview, 'EXPERIMENTAL '+record['prediction'], (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
            if not cv2.imwrite(str(args.preview), preview):
                raise OSError('Cannot write preview')
        print(json.dumps(record, ensure_ascii=False), flush=True)
        return
    remote = args.source.startswith(('http://', 'https://', 'rtsp://'))
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        cap.release()
        raise ValueError('Cannot open source')
    fps = cap.get(cv2.CAP_PROP_FPS)
    last_time, index, next_sample, count = -1., -1, 0., 0
    started = time.monotonic()
    try:
        with args.jsonl.open('x', encoding='utf-8') as output:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                index += 1
                timestamp = time.monotonic()-started if remote else cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if not np.isfinite(timestamp) or timestamp < last_time or (index > 0 and timestamp == last_time):
                    if remote or not np.isfinite(fps) or fps <= 0:
                        raise ValueError('No usable source timestamp')
                    timestamp = index / fps
                last_time = timestamp
                if timestamp+1e-6 < next_sample:
                    continue
                next_sample = timestamp+1/args.sample_hz
                # Match existing video feature preparation's aspect-preserving resize.
                factor = min(1., 1280/max(image.shape[:2]))
                if factor < 1:
                    image = cv2.resize(image, (round(image.shape[1]*factor), round(image.shape[0]*factor)))
                record, result = predict_frame(image, pose, classifier, checkpoint, args.device, threshold)
                record['time_s'] = timestamp
                output.write(json.dumps(record, ensure_ascii=False)+'\n')
                count += 1
                if args.show:
                    preview = result.plot()
                    cv2.putText(preview, 'EXPERIMENTAL '+record['prediction'], (12, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
                    cv2.imshow('Experimental static posture', preview)
                    if cv2.waitKey(1) & 0xff == ord('q'):
                        break
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
    print(f'Saved {count} posture predictions: {args.jsonl}')


if __name__ == '__main__':
    main()
