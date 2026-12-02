"""Automatically audit downloaded footage, retaining all annotation uncertainty."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

from download_public_expansion_20261018 import BASE, ROOT, FROZEN, read, save, sha


def media_check(row):
    import cv2
    import math
    path = Path(row['local_path'])
    capture = cv2.VideoCapture(str(path))
    try:
        count, fps = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or count < 2:
            raise ValueError('Invalid video metadata')
        indices = [0, int(count // 2), max(0, int(count) - 2)]
        frame_checks = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError('Cannot decode sample frame ' + str(index))
            frame_checks.append({'frame': index, 'mean_luma': float(frame.mean()),
                                 'width': frame.shape[1], 'height': frame.shape[0]})
        return {**row, 'reported_frames': int(count), 'fps': fps, 'duration_s': count / fps,
                'decoded_samples': frame_checks, 'sample_decode_passed': True,
                'full_decode_verified': False, 'admitted_to_training': False,
                'review_status': 'requires_visual_label_interval_and_person_visibility_review'}
    finally:
        capture.release()


def previews(rows):
    import cv2
    import numpy as np
    folder = ROOT / 'review'
    folder.mkdir(exist_ok=True)
    groups = {}
    for row in rows:
        key = row['dataset'] + '/' + row['proposed_label']
        groups.setdefault(key, []).append(row)
    index = []
    for key, candidates in sorted(groups.items()):
        candidates.sort(key=lambda row: hashlib.sha256(row['relative_path'].encode()).hexdigest())
        selected, per_group = [], Counter()
        for row in candidates:
            if per_group[row['group']] >= 2:
                continue
            selected.append(row)
            per_group[row['group']] += 1
            if len(selected) == 12:
                break
        canvas = np.full((len(selected) * 150, 780, 3), 235, np.uint8)
        for i, row in enumerate(selected):
            capture = cv2.VideoCapture(row['local_path'])
            for j, sample in enumerate(row['decoded_samples']):
                capture.set(cv2.CAP_PROP_POS_FRAMES, sample['frame'])
                ok, frame = capture.read()
                if ok:
                    canvas[i*150+22:(i+1)*150, j*260:(j+1)*260] = cv2.resize(frame, (260, 128))
                cv2.putText(canvas, str(i) + ' ' + row['proposed_label'] + ' f' + str(sample['frame']),
                            (j*260+3, i*150+16), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
            capture.release()
            index.append({'sheet': key.replace('/', '_') + '.jpg', 'row': i,
                          'source': row['local_path'], 'proposed_label': row['proposed_label'],
                          'group': row['group'], 'sample_frames': row['decoded_samples']})
        if selected:
            cv2.imwrite(str(folder / (key.replace('/', '_') + '.jpg')), canvas)
    save(folder / 'index.json', index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    status_path = ROOT / 'audit_status.json'
    save(status_path, {'stage': 'waiting_for_download', 'pid': os.getpid()})
    while args.wait:
        manifest = ROOT / 'download_manifest.json'
        if manifest.exists() and read(manifest)['status'] != 'downloading':
            break
        info = read(ROOT / 'worker.json')
        try:
            command = (Path('/proc') / str(info['pid']) / 'cmdline').read_bytes()
        except FileNotFoundError:
            raise RuntimeError('Download process exited before final manifest; rerun downloader')
        if b'download_public_expansion_20261018.py' not in command:
            raise RuntimeError('Download worker identity changed before completion')
        time.sleep(30)
    plan, manifest = read(ROOT / 'plan.json'), read(ROOT / 'download_manifest.json')
    if sha(FROZEN) != plan['frozen_source_sha256']:
        raise RuntimeError('Frozen original source manifest changed')
    original = read(FROZEN)
    held_hashes = {row.get('source_sha256') for row in original if row['split'] != 'train'} - {None}
    old_hashes = {row.get('source_sha256') for row in original} - {None}
    held_groups = {row['group'] for row in original if row['split'] != 'train'}
    import cv2
    cv2.setNumThreads(1)
    save(status_path, {'stage': 'auditing_media', 'pid': os.getpid(), 'expected': len(manifest['files'])})
    folder = ROOT / 'audit_records'
    folder.mkdir(exist_ok=True)
    good, bad, seen = [], [], set()
    with ThreadPoolExecutor(3) as pool:
        tasks = {pool.submit(media_check, row): row for row in manifest['files']}
        for task in as_completed(tasks):
            row = tasks[task]
            try:
                result = task.result()
                result['duplicate_of_old_source'] = row['sha256'] in old_hashes
                result['duplicate_within_new_download'] = row['sha256'] in seen
                result['heldout_group_or_exact_content_conflict'] = row['sha256'] in held_hashes or row['group'] in held_groups
                seen.add(row['sha256'])
                save(folder / (hashlib.sha256(row['relative_path'].encode()).hexdigest()[:24] + '.json'), result)
                good.append(result)
            except Exception as error:
                bad.append({'source': row['local_path'], 'error': str(error)})
            if (len(good) + len(bad)) % 100 == 0:
                save(status_path, {'stage': 'auditing_media', 'completed': len(good), 'failures': len(bad), 'pid': os.getpid()})
                print('AUDITED', len(good), 'failed', len(bad), flush=True)
    good.sort(key=lambda row: row['relative_path'])
    previews(good)
    summary = {'stage': 'audit_complete_pending_visual_review', 'download_expected': manifest['expected'],
               'download_completed': manifest['completed'], 'download_failures': manifest['failures'],
               'decode_passed': len(good), 'decode_failures': bad,
               'counts': dict(Counter(row['dataset'] + '/' + row['proposed_label'] for row in good)),
               'exact_duplicate_of_old': sum(row['duplicate_of_old_source'] for row in good),
               'exact_duplicate_within_new': sum(row['duplicate_within_new_download'] for row in good),
               'heldout_conflicts': sum(row['heldout_group_or_exact_content_conflict'] for row in good),
               'source_manifest_unchanged': sha(FROZEN) == plan['frozen_source_sha256'],
               'admitted_to_training': 0, 'training_started': False,
               'limitations': ['First/middle/last decode sampling is not full-video verification.',
                               'Exact file hash deduplication does not exclude re-encoded copies or same original recordings.',
                               'Published clip labels still require temporal and person-visibility review.',
                               'XRF55 squat cycles include standing; never label the full cycle as static squatting.',
                               'SPHAR can include small or off-screen subjects and camera motion.'],
               'files': good}
    save(ROOT / 'media_audit.json', summary)
    save(status_path, {key: value for key, value in summary.items() if key != 'files'})
    print('AUDIT_FINISHED', len(good), 'pending visual annotation review', flush=True)


if __name__ == '__main__':
    main()
