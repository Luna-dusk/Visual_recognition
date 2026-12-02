#!/usr/bin/env python3
"""Audit supplied static synthetic pose images without changing source files."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

LABELS = {'站立': 'standing_still', '蹲姿': 'squatting', '坐姿': 'sitting',
          '弯腰': 'bending', '趴下静止': 'prone_still', '蜷缩手放腹部': 'curled_up'}
BODY = [5, 6, 11, 12, 13, 14, 15, 16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='0')
    parser.add_argument('--model', type=Path,
                        default=Path(__file__).parent / 'weights/yolo26n-pose.pt')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new directory to preserve earlier audits')
    sources = sorted(p for folder in LABELS for p in (args.source / folder).glob('*')
                     if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'} and p.is_file())
    if not sources:
        parser.error('No images found')
    args.output.mkdir(parents=True)
    (args.output / 'pose_previews').mkdir()
    model = YOLO(str(args.model))
    records, tiles = [], []
    for index, source in enumerate(sources, 1):
        ident = f'i{index:03d}'
        item = {'id': ident, 'source': str(source), 'folder': source.parent.name,
                'candidate_label': LABELS.get(source.parent.name), 'source_type': 'ai_generated_user_supplied',
                'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'subject_id': None, 'generation_group': 'user_supplied_pose_images_20261016',
                'split': 'unassigned', 'included_in_training': False,
                'label_basis': 'folder candidate label; visual review required; static posture only'}
        try:
            with Image.open(source) as im:
                im.load()
                item['stored_size'] = list(im.size)
                decoded = ImageOps.exif_transpose(im).convert('RGB')
            item['display_size'] = list(decoded.size)
            item['decoded'] = True
            frame = cv2.cvtColor(np.asarray(decoded), cv2.COLOR_RGB2BGR)
            result = model.predict(frame, device=args.device, imgsz=640, conf=.25, verbose=False)[0]
            people = []
            if result.keypoints is not None and result.keypoints.conf is not None:
                for number in range(len(result.boxes)):
                    conf = result.keypoints.conf[number].cpu().numpy()
                    xy = result.keypoints.xy[number].cpu().numpy()
                    people.append({'bbox_xyxy': result.boxes.xyxy[number].cpu().numpy().tolist(),
                                   'box_confidence': float(result.boxes.conf[number]),
                                   'keypoints_xy': xy.tolist(), 'keypoints_confidence': conf.tolist(),
                                   'body_keypoints_conf_ge_0_5': int((conf[BODY] >= .5).sum()),
                                   'body_keypoints_below_0_5_indices': [k for k in BODY if conf[k] < .5]})
            item['detected_people'] = len(result.boxes)
            item['people'] = people
            # Same coarse coverage threshold as the existing temporal feature extractor.
            # This checks extractability, not keypoint location correctness or action accuracy.
            item['passes_existing_pose_coverage_gate'] = (
                len(people) == 1 and people[0]['body_keypoints_conf_ge_0_5'] >= 3)
            if len(people) == 1:
                np.savez_compressed(args.output / f'{ident}_pose.npz',
                                    keypoints_xy=np.asarray(people[0]['keypoints_xy'], dtype=np.float32),
                                    keypoints_confidence=np.asarray(people[0]['keypoints_confidence'], dtype=np.float32),
                                    bbox_xyxy=np.asarray(people[0]['bbox_xyxy'], dtype=np.float32))
            preview = result.plot()
            preview_path = args.output / 'pose_previews' / f'{ident}.jpg'
            cv2.imwrite(str(preview_path), preview)
            item['pose_preview'] = str(preview_path.relative_to(args.output))
            tile = Image.new('RGB', (600, 490), 'white')
            thumb = Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
            thumb.thumbnail((600, 450))
            tile.paste(thumb, ((600-thumb.width)//2, 0))
            body_count = people[0]['body_keypoints_conf_ge_0_5'] if len(people) == 1 else '-'
            ImageDraw.Draw(tile).text((10, 460), f'{ident} {item["candidate_label"]} | people={len(result.boxes)} | body={body_count}/8', fill='black')
            tiles.append(tile)
        except Exception as exc:
            item['decoded'] = item.get('decoded', False)
            item['error'] = f'{type(exc).__name__}: {exc}'
        records.append(item)
        print(json.dumps({k: v for k, v in item.items() if k not in {'people', 'sha256'}}, ensure_ascii=False), flush=True)
    columns = 3
    sheet = Image.new('RGB', (columns*600, ((len(tiles)+columns-1)//columns)*490), 'white')
    for number, tile in enumerate(tiles):
        sheet.paste(tile, ((number % columns)*600, (number // columns)*490))
    if tiles:
        sheet.save(args.output / 'pose_contact_sheet.jpg', quality=92)
    counts = Counter(item['folder'] for item in records)
    hashes = Counter(item['sha256'] for item in records)
    summary = {'images': len(records), 'counts_by_folder': dict(counts),
               'decoded_images': sum(item.get('decoded', False) for item in records),
               'pose_errors': sum('error' in item for item in records),
               'single_person_images': sum(item.get('detected_people') == 1 for item in records),
               'pose_coverage_gate_passes': sum(item.get('passes_existing_pose_coverage_gate', False) for item in records),
               'duplicate_hash_groups': [h for h, count in hashes.items() if count > 1],
               'trained': False, 'recognition_accuracy_measured': False,
               'model': str(args.model), 'imgsz': 640, 'box_conf_threshold': .25,
               'keypoint_conf_threshold': .5,
               'warning': 'Static synthetic images; coverage is not landmark correctness or action accuracy. No temporal or thermal ground truth.'}
    for name, value in [('audit.json', records), ('summary.json', summary)]:
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
