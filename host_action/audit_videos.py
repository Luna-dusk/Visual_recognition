#!/usr/bin/env python3
"""Decode supplied videos and create review sheets without modifying sources."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

LABELS = {'站立': 'standing_still', '跑步': 'running', '摔倒': 'falling',
          '趴下静止': 'prone_still', '蹲下': 'squatting_cycle', '卷腹': 'curled_up',
          '走路': 'walking', '坐下': 'sitting', '弯腰': 'bending'}


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def panel(image, caption):
    canvas = np.zeros((282, 192, 3), np.uint8)
    factor = min(192 / image.shape[1], 256 / image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1] * factor)),
                                max(1, round(image.shape[0] * factor))))
    x, y = (192 - resized.shape[1]) // 2, (256 - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    cv2.putText(canvas, caption, (4, 275), cv2.FONT_HERSHEY_SIMPLEX,
                .38, (255, 255, 255), 1)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    samples_dir = args.output / 'samples'
    samples_dir.mkdir()
    videos = sorted(path for path in args.source.rglob('*')
                    if path.suffix.lower() in ('.mp4', '.mov', '.avi', '.mkv', '.webm'))
    report = []
    sheets = defaultdict(list)
    for number, path in enumerate(videos, 1):
        folder = path.parent.name
        clip_id = f'v{number:03d}'
        item = {'id': clip_id, 'source': str(path.resolve()), 'folder': folder,
                'candidate_action': LABELS.get(folder, 'unknown'),
                'sha256': digest(path), 'bytes': path.stat().st_size,
                'label_status': 'pending_interval_review', 'verified_segments': [],
                'subject': None, 'capture_group': None, 'split': None}
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            item['error'] = 'cannot open video'
            cap.release()
            report.append(item)
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        targets = {round(max(0, declared - 1) * fraction)
                   for fraction in (0, .1, .25, .5, .75, .9, .99)}
        item.update(fps_metadata=fps, declared_frames=declared,
                    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        count = backwards = repeated = 0
        previous = last = None
        samples = []
        panels = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            stamp = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            if previous is not None:
                backwards += stamp < previous
                repeated += stamp == previous
            previous = last = stamp
            if count in targets:
                filename = f'{clip_id}_{count:06d}.jpg'
                # Full-size review samples; training never uses resized review panels.
                cv2.imwrite(str(samples_dir / filename), image)
                samples.append({'frame_index': count, 'video_time_s': stamp,
                                'image': f'samples/{filename}'})
                panels.append(panel(image, f'{clip_id} t={stamp:.2f}s'))
            count += 1
        cap.release()
        item.update(decoded_frames=count, last_timestamp_s=last,
                    duration_s=count / fps if fps > 0 else None,
                    timestamp_backwards=backwards, repeated_timestamps=repeated,
                    samples=samples, full_decode_matches_header=count == declared)
        if panels:
            panels += [np.zeros_like(panels[0])] * (7 - len(panels))
            sheets[folder].append(np.concatenate(panels[:7], axis=1))
        report.append(item)
        (args.output / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(f'{number}/{len(videos)} {folder}/{path.name}: {count} frames, {item["duration_s"]}s', flush=True)
    for folder, rows in sheets.items():
        cv2.imwrite(str(args.output / f'{folder}_review.jpg'), np.concatenate(rows, axis=0))
    by_hash = defaultdict(list)
    for item in report:
        by_hash[item['sha256']].append(item['id'])
    summary = {'source': str(args.source.resolve()), 'videos': len(report),
               'categories': {folder: sum(item['folder'] == folder for item in report)
                              for folder in sorted({item['folder'] for item in report})},
               'duration_s': sum(item.get('duration_s') or 0 for item in report),
               'decoded_frames': sum(item.get('decoded_frames', 0) for item in report),
               'exact_duplicate_groups': [ids for ids in by_hash.values() if len(ids) > 1],
               'decode_mismatch_or_error': [item['id'] for item in report
                                            if not item.get('full_decode_matches_header')],
               'note': 'Folder names are candidate labels; temporal annotation remains pending. '
                       'Exact hashes do not detect differently encoded copies or shared source footage.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
