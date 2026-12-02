"""Audit downloaded RGB files; extract only selected HMDB51 video classes."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent / 'data/external'
HMDB_CLASSES = ['fall_floor', 'run', 'sit', 'stand', 'walk']


def extract_checked(archive, dest, suffix):
    listing = subprocess.run(['bsdtar', '-tf', str(archive)], check=True,
                             capture_output=True, text=True).stdout.splitlines()
    detailed = subprocess.run(['bsdtar', '-tvf', str(archive)], check=True,
                              capture_output=True, text=True).stdout.splitlines()
    if len(listing) != len(detailed):
        raise ValueError('Ambiguous archive listing')
    for name, details in zip(listing, detailed):
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name:
            raise ValueError(f'Unsafe archive path: {name}')
        if details[:1] not in {'-', 'd'}:
            raise ValueError(f'Unexpected archive member type: {name}')
        if details[:1] != 'd' and path.suffix.lower() != suffix:
            raise ValueError(f'Unexpected archive member: {name}')
    marker = dest / '.extraction_checks' / (archive.name + '.json')
    if marker.exists() and all((dest / name).exists() for name in listing):
        return listing
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(['bsdtar', '-xf', str(archive), '-C', str(dest)], check=True)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({'archive': str(archive), 'members': listing}, indent=2))
    return listing


def hmdb():
    root = ROOT / 'hmdb51'
    archive = root / 'hmdb51_org.rar'
    if not archive.exists():
        raise RuntimeError('HMDB51 download not complete')
    classes = root / 'class_archives'
    extract_checked(archive, classes, '.rar')
    videos = root / 'videos'
    for label in HMDB_CLASSES:
        extract_checked(classes / f'{label}.rar', videos, '.avi')
    splits = root / 'official_splits'
    extract_checked(root / 'test_train_splits.rar', splits, '.txt')
    all_names = [p.name for p in classes.glob('*.rar')]
    (root / 'extraction_manifest.json').write_text(json.dumps({
        'archive_classes': sorted(all_names), 'selected_classes': HMDB_CLASSES,
        'selected_videos': dict(Counter(p.parent.name for p in videos.rglob('*.avi'))),
        'note': 'sit/stand are sitting-down/standing-up motions; not static posture labels. No curled-up class.'}, indent=2))
    return list(videos.rglob('*.avi'))


def inspect(path, full=False):
    capture = cv2.VideoCapture(str(path))
    reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    read = 0
    middle = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        read += 1
        if middle is None or read == max(1, reported // 2):
            middle = frame
        if not full:
            break
    capture.release()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = {'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size,
              'sha256': digest, 'reported_frames': reported,
              'fps': fps, 'decoded_frames': read, 'full_decode': full,
              'decoded_until_end': full and read > 0,
              'reported_minus_decoded': reported - read if full else None,
              'ok': read > 0 and (not full or read == reported)}
    if middle is not None:
        result['width'], result['height'] = middle.shape[1], middle.shape[0]
        result['mean_luma'] = round(float(cv2.cvtColor(middle, cv2.COLOR_BGR2GRAY).mean()), 2)
        if full:
            thumbnail = cv2.resize(middle, (384, 216))
            cv2.putText(thumbnail, path.stem[:42], (5, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)
            return result, thumbnail
    return result, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['xrf55', 'hmdb51'])
    args = parser.parse_args()
    root = ROOT / args.dataset
    paths = hmdb() if args.dataset == 'hmdb51' else sorted((root / 'videos').rglob('*.mkv'))
    if not paths:
        raise RuntimeError('No videos to inspect')
    results = []
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for result, _ in pool.map(inspect, paths):
            results.append(result)
    selected = []
    if args.dataset == 'xrf55':
        groups = {}
        for p in paths:
            key = (p.parts[-4], p.stem.split('_')[1])
            groups.setdefault(key, []).append(p)
        for group in sorted(groups):
            values = sorted(groups[group])
            selected.extend([values[0], values[len(values)//2]])
    else:
        for label in HMDB_CLASSES:
            values = sorted(p for p in paths if p.parent.name == label)
            selected.extend(values[::max(1, len(values)//4)][:4])
    full, thumbs = [], []
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for result, thumbnail in pool.map(lambda p: inspect(p, True), selected):
            full.append(result)
            if thumbnail is not None:
                thumbs.append(thumbnail)
    for offset in range(0, len(thumbs), 12):
        tiles = thumbs[offset:offset+12]
        tiles.extend([np.zeros((216, 384, 3), np.uint8)] * ((-len(tiles)) % 4))
        sheet = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(str(root / f'preview_{offset//12:02d}.jpg'), sheet)
    report = {'dataset': args.dataset, 'video_count': len(paths),
              'bytes': sum(p.stat().st_size for p in paths),
              'header_and_first_frame_pass': sum(v['ok'] for v in results),
              'fully_decoded_sample_count': len(full),
              'fully_decoded_sample_pass': sum(v['ok'] for v in full),
              'decoded_until_end_samples': sum(v['decoded_until_end'] for v in full),
              'frame_count_mismatches': sum(v['reported_minus_decoded'] != 0 for v in full),
              'audit_note': 'Frame counts from container metadata are compared with actual decoded counts. Mismatches are retained for review, not silently accepted as exact matches.',
              'files': results, 'full_decode_samples': full}
    if args.dataset == 'hmdb51':
        report['class_counts'] = dict(Counter(p.parent.name for p in paths))
    else:
        report['action_counts'] = dict(Counter(p.stem.split('_')[1] for p in paths))
        report['scene_subject_groups'] = sorted({f'{p.parts[-4]}/{p.parts[-3]}' for p in paths})
    (root / 'media_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['files', 'full_decode_samples']}, indent=2))
    if any(v['decoded_frames'] == 0 for v in results + full):
        raise SystemExit('Some media could not decode any frame; see media_audit.json')
    if report['frame_count_mismatches']:
        print('REVIEW: decoded frame counts differ from container counts; see media_audit.json')


if __name__ == '__main__':
    main()
