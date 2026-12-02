#!/usr/bin/env python3
"""Check pretrained pose extraction on already-decoded video review samples."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit_dir', type=Path)
    parser.add_argument('--device', default='0')
    parser.add_argument('--model', type=Path,
                        default=Path(__file__).parent / 'weights/yolo26n-pose.pt')
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error('Local model weights are required')
    videos = json.loads((args.audit_dir / 'audit.json').read_text(encoding='utf-8'))
    model = YOLO(str(args.model))
    report = []
    pose_dir = args.audit_dir / 'pose_samples'
    pose_dir.mkdir(exist_ok=True)
    for video in videos:
        item = {'id': video['id'], 'source': video['source'], 'folder': video['folder'], 'samples': []}
        for sample in video.get('samples', []):
            path = args.audit_dir / sample['image']
            result = model.predict(str(path), device=args.device, imgsz=640, conf=.25, verbose=False)[0]
            people = []
            if result.keypoints is not None:
                for number in range(len(result.boxes)):
                    confidence = result.keypoints.conf[number].cpu().numpy()
                    body = confidence[[5, 6, 11, 12, 13, 14, 15, 16]]
                    people.append({'bbox_xyxy': result.boxes.xyxy[number].cpu().numpy().tolist(),
                                   'box_confidence': float(result.boxes.conf[number]),
                                   'keypoints_xy': result.keypoints.xy[number].cpu().numpy().tolist(),
                                   'keypoints_confidence': confidence.tolist(),
                                   'body_keypoints_conf_ge_0_5': int((body >= .5).sum())})
            item['samples'].append({'video_time_s': sample['video_time_s'],
                                    'detected_people': len(result.boxes), 'people': people})
            # Keep one annotated preview per video; all sample measurements remain in JSON.
            if sample == video['samples'][len(video['samples']) // 2]:
                preview = result.plot()
                factor = min(1, 1280 / max(preview.shape[:2]))
                if factor < 1:
                    preview = cv2.resize(preview, (round(preview.shape[1] * factor),
                                                  round(preview.shape[0] * factor)))
                cv2.imwrite(str(pose_dir / f'{video["id"]}.jpg'), preview)
        single = [sample for sample in item['samples'] if sample['detected_people'] == 1]
        item['sample_count'] = len(item['samples'])
        item['single_person_samples'] = len(single)
        item['no_person_samples'] = sum(sample['detected_people'] == 0 for sample in item['samples'])
        item['multiple_person_samples'] = sum(sample['detected_people'] > 1 for sample in item['samples'])
        item['single_person_body_keypoints_ge_0_5_mean'] = float(np.mean([
            sample['people'][0]['body_keypoints_conf_ge_0_5'] for sample in single])) if single else None
        report.append(item)
        (args.audit_dir / 'pose_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({key: value for key, value in item.items() if key != 'samples'}, ensure_ascii=False), flush=True)
    print('Pose sample audit complete; this is not action training or accuracy validation.')


if __name__ == '__main__':
    main()
