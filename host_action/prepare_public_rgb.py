"""Prepare video-disjoint keyframes for YOLO RGB image classification."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from rgb_classification import CLASS_MAP, source_date, split_for_date, prepare_rgb

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / 'data/prepared/darkact_rgb_20261017'


def main():
    if OUTPUT.exists():
        raise FileExistsError('Existing prepared dataset must not be overwritten')
    OUTPUT.mkdir(parents=True)
    root = BASE / 'data/external/darkact/extracted/ARIM_v1/videos/RGB'
    clips, rows, errors = [], [], []
    cv2.setNumThreads(2)
    for category, label in CLASS_MAP.items():
        for path in sorted((root/category).glob('*.mp4')):
            date = source_date(path)
            clip = {'id': path.stem, 'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'class': label, 'split': split_for_date(date), 'group': date,
                    'group_basis': 'filename date, not verified actor ID or original capture session'}
            cap = cv2.VideoCapture(str(path))
            length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            clip.update(frames=length, fps=fps)
            if length < 3 or fps <= 0:
                errors.append({'source': str(path), 'error': 'invalid metadata'})
                cap.release()
                continue
            clip_rows = []
            for index in sorted(set(round((length-1)*f) for f in [.25, .5, .75])):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = cap.read()
                if not ok:
                    errors.append({'source': str(path), 'frame': index, 'error': 'decode failed'})
                    continue
                output = prepare_rgb(image)
                clip_rows.append({**clip, 'frame': index, 'time_s': index/fps,
                                  'pixel_sha256': hashlib.sha256(output.tobytes()).hexdigest(),
                                  '_image': output})
            cap.release()
            clips.append(clip)
            rows.extend(clip_rows)
    # Exact duplicate decoded content: hold out all lower-priority source clips,
    # not just a single matching frame. Conflicting-label pixels are ambiguous.
    buckets = defaultdict(list)
    for row in rows:
        buckets[row['pixel_sha256']].append(row)
    excluded = {}
    priority = {'train': 0, 'val': 1, 'test': 2}
    for bucket in buckets.values():
        if len({x['class'] for x in bucket}) > 1:
            for row in bucket:
                excluded[row['id']] = 'identical decoded image has conflicting class labels'
        elif len({x['split'] for x in bucket}) > 1:
            keep = max(priority[x['split']] for x in bucket)
            for row in bucket:
                if priority[row['split']] < keep:
                    excluded[row['id']] = 'decoded image duplicates a held-out source'
    manifests, seen = [], set()
    for row in rows:
        if row['id'] in excluded:
            continue
        key = (row['split'], row['pixel_sha256'])
        if key in seen:
            continue
        seen.add(key)
        output = OUTPUT / row['split'] / row['class'] / f"{row['id']}_f{row['frame']:06d}.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), row['_image']):
            raise OSError(output)
        manifests.append({k:v for k,v in row.items() if k != '_image'} | {'image': str(output)})
    (OUTPUT / 'frame_manifest.json').write_text(json.dumps(manifests, indent=2))
    (OUTPUT / 'source_manifest.json').write_text(json.dumps(clips, indent=2))
    summary = {'clips_considered': len(clips), 'frames': len(manifests),
               'counts': {s: dict(Counter(x['class'] for x in manifests if x['split']==s)) for s in priority},
               'excluded_clips': excluded, 'decode_errors': errors,
               'preprocessing': {'gamma': .5, 'mask_top_bottom_fraction': .05, 'square_pad': 320},
               'limitations': ['Clip-level labels were inherited by three middle keyframes; precise per-frame posture labels are unavailable.',
                              'Filename dates do not consistently match visible camera timestamps. Original sessions and identities are unknown; re-exported/near-duplicate footage may span splits.',
                              'Exact decoded duplicates are excluded across splits, but this does not prove original-source independence.',
                              'Single-frame classification cannot prove motion, duration or human presence. Closed five-class experiment only.']}
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    for split in priority:
        if set(summary['counts'][split]) != set(CLASS_MAP.values()):
            raise ValueError(f'Missing classes after deduplication: {split}')
    print(json.dumps(summary | {'excluded_clips': len(excluded)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
