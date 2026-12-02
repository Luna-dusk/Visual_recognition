#!/usr/bin/env python3
"""Extract timestamped COCO keypoints for the initial single-person dataset."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--model', type=Path,
                        default=Path(__file__).parent / 'weights/yolo26n-pose.pt')
    parser.add_argument('--device', default='0', help='0 for the GPU, cpu for CPU')
    args = parser.parse_args()
    # Avoid silently fetching a different model if the path is wrong.
    if not args.model.is_file():
        parser.error(f'模型文件不存在：{args.model}')
    import numpy as np
    from ultralytics import YOLO

    rows = [json.loads(line) for line in
            (args.clip / 'rgb.jsonl').read_text(encoding='utf-8').splitlines()]
    if not rows:
        parser.error('没有 RGB 帧')
    model = YOLO(str(args.model))
    count = len(rows)
    xy = np.full((count, 17, 2), np.nan, dtype=np.float32)
    confidence = np.zeros((count, 17), dtype=np.float32)
    boxes = np.full((count, 4), np.nan, dtype=np.float32)
    detection_count = np.zeros(count, dtype=np.int32)
    valid = np.zeros(count, dtype=bool)
    for index, row in enumerate(rows):
        result = model.predict(str(args.clip / row['file']), device=args.device,
                               imgsz=640, conf=.25, verbose=False)[0]
        detection_count[index] = len(result.boxes)
        # Do not switch identity by arbitrarily choosing one person in a crowd.
        if len(result.boxes) == 1 and result.keypoints is not None:
            if tuple(result.keypoints.xy.shape) != (1, 17, 2):
                raise ValueError('预期 COCO 17 个关键点，请核对模型')
            if result.keypoints.conf is None:
                raise ValueError('模型缺少关键点置信度')
            xy[index] = result.keypoints.xy[0].cpu().numpy()
            confidence[index] = result.keypoints.conf[0].cpu().numpy()
            boxes[index] = result.boxes.xyxy[0].cpu().numpy()
            valid[index] = True
        if (index + 1) % 50 == 0:
            print(f'{index + 1}/{count}', flush=True)
    output = args.clip / 'pose.npz'
    temporary = output.with_suffix('.npz.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, received_s=np.array([row['received_s'] for row in rows]),
                            xy_pixels=xy, confidence=confidence, bbox_xyxy=boxes,
                            detection_count=detection_count, single_person=valid)
    temporary.replace(output)
    summary = {'model': str(args.model.resolve()), 'device': args.device,
               'frames': count, 'single_person_frames': int(valid.sum()),
               'no_person_frames': int((detection_count == 0).sum()),
               'multiple_person_frames': int((detection_count > 1).sum()),
               'note': 'Pretrained keypoints only, not action predictions or training. '
                       'single_person does not imply reliable keypoints. '
                       'Retain confidence; missing/ambiguous frames are not interpolated.'}
    (args.clip / 'pose_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
