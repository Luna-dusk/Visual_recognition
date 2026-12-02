"""Train new and old footage together after explicit annotation admission.

Read-only reuse of the previous frozen validation/test segments and RGB cache.
Admission format is documented in data/external/expansion_20261018/approval_format.json.
The heartbeat reviews footage and writes approved_sources.json before launch.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

from download_public_expansion_20261018 import BASE, ROOT, read, save, sha

OLD = BASE / 'data/prepared/rgb_video_20261017'
OUT = BASE / 'data/prepared/expanded_rgb_video_20261018'
RUN = BASE / 'data/runs/expanded_rgb_video_20261018'
APPROVED = ROOT / 'approved_sources.json'


def validate_download_inventory(manifest, plan):
    if manifest['status'] == 'download_complete_pending_review' and manifest['completed'] == manifest['expected'] and not manifest['failures']:
        return
    exclusions_path = ROOT / 'excluded_downloads.json'
    if manifest['status'] != 'download_incomplete' or not exclusions_path.exists():
        raise RuntimeError('Downloads not complete; resume failed downloads first')
    exclusions = read(exclusions_path)
    if exclusions['download_manifest_sha256'] != sha(ROOT / 'download_manifest.json'):
        raise RuntimeError('Excluded-source inventory changed')
    excluded = exclusions['excluded']
    failures = {row['relative_path'] for row in manifest['failures']}
    if {row['relative_path'] for row in excluded} != failures or len(excluded) != len(failures) or manifest['completed'] + len(excluded) != manifest['expected']:
        raise RuntimeError('Unresolved download failures remain')
    planned = {row['relative_path']: row for row in plan['rows']}
    for item in excluded:
        row = planned[item['relative_path']]
        path = ROOT / 'videos' / row['relative_path']
        first = ROOT / 'rejected_downloads/first_attempt' / row['relative_path']
        data = path.read_bytes()
        blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        if (row['dataset'] != 'SPHAR' or blob != row.get('git_blob_sha1') or
                data[4:8] == b'ftyp' or sha(path) != item['sha256'] or
                sha(first) != item['sha256'] or item.get('fresh_retry_identical') is not True or
                item.get('reason') != 'publisher_blob_is_not_mp4_confirmed_identical_after_fresh_retry'):
            raise RuntimeError('Unverified terminal source exclusion')


def validate_admission(item, downloaded, held_groups, held_hashes, labels):
    path = item['local_path']
    if path not in downloaded:
        raise ValueError('Unverified download: ' + path)
    row = downloaded[path]
    if row['group'] in held_groups or row['sha256'] in held_hashes:
        raise ValueError('Held-out source/group conflict')
    if item.get('reviewed') is not True or not item.get('review_note', '').strip():
        raise ValueError('Missing visual annotation review')
    if row.get('heldout_group_or_exact_content_conflict') or row.get('duplicate_of_old_source') or row.get('duplicate_within_new_download'):
        raise ValueError('Unresolved duplicate or held-out conflict')
    if not row.get('sample_decode_passed'):
        raise ValueError('Decode check failed')
    segments = item['segments']
    if not segments:
        raise ValueError('No reviewed action intervals')
    for seg in segments:
        start, end = float(seg['start_s']), float(seg['end_s'])
        allowed = seg['allowed_labels']
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= row['duration_s'] + 1e-3:
            raise ValueError('Annotation interval outside video')
        if not allowed or len(allowed) != len(set(allowed)) or any(label not in labels for label in allowed):
            raise ValueError('Invalid allowed action labels')
        if not seg.get('basis', '').strip():
            raise ValueError('Missing annotation basis')
        if row['proposed_label'] == 'squatting' and allowed == ['squatting'] and end - start > row['duration_s'] * .8:
            raise ValueError('Do not treat a squat cycle as an entirely static squat')
    return row


def prepare():
    import rgb_video_pipeline as rgb
    manifest = read(ROOT / 'download_manifest.json')
    audit = read(ROOT / 'media_audit.json')
    plan = read(ROOT / 'plan.json')
    validate_download_inventory(manifest, plan)
    if audit['stage'] != 'audit_complete_pending_visual_review' or not audit['source_manifest_unchanged']:
        raise RuntimeError('Media audit incomplete or original sources changed')
    if sha(OLD / 'source_manifest.json') != plan['frozen_source_sha256']:
        raise RuntimeError('Frozen original source manifest changed')
    approval = read(APPROVED)
    if approval['download_manifest_sha256'] != sha(ROOT / 'download_manifest.json'):
        raise RuntimeError('Approval belongs to different download inventory')
    old_sources, old_segments = read(OLD / 'source_manifest.json'), read(OLD / 'segments.json')
    held_groups = {row['group'] for row in old_sources if row['split'] != 'train'}
    old_hashes = {row.get('source_sha256') for row in old_sources} - {None}
    downloaded = {row['local_path']: row for row in audit['files']}
    additions, hashes, paths = [], set(), set()
    for item in approval['files']:
        row = validate_admission(item, downloaded, held_groups, old_hashes, rgb.LABELS)
        if row['sha256'] in hashes or row['local_path'] in paths:
            raise ValueError('Duplicate admission')
        if sha(Path(row['local_path'])) != row['sha256']:
            raise ValueError('Video changed after download verification')
        hashes.add(row['sha256']); paths.add(row['local_path'])
        additions.append({'id': hashlib.sha256(('new20261018/' + row['sha256']).encode()).hexdigest()[:20],
                          'source': row['local_path'], 'dataset': row['dataset'], 'group': row['group'],
                          'split': 'train', 'kind': 'video', 'source_sha256': row['sha256'],
                          'segments': [{**seg, 'rgb_allowed': True} for seg in item['segments']],
                          'review_note': item['review_note']})
    if not additions:
        raise ValueError('No reviewed new training footage; do not repeat unchanged training')
    frozen = lambda segments: hashlib.sha256(json.dumps([seg for seg in segments if seg['split'] != 'train'], sort_keys=True).encode()).hexdigest()
    rgb.OUT, rgb.RUN = OUT, RUN
    OUT.mkdir(parents=True, exist_ok=True)
    configuration = {'old_sources_sha256': sha(OLD / 'source_manifest.json'),
                     'old_segments_sha256': sha(OLD / 'segments.json'),
                     'approval_sha256': sha(APPROVED), 'frozen_heldout_sha256': frozen(old_segments)}
    if (OUT / 'configuration.json').exists() and read(OUT / 'configuration.json') != configuration:
        raise RuntimeError('Experiment admission changed; choose a new experiment directory')
    save(OUT / 'configuration.json', configuration)
    # Old arrays refer to existing cache paths; do not duplicate or rewrite them.
    save(OUT / 'source_manifest.json', old_sources + additions)
    records = []
    for index, row in enumerate(additions, 1):
        records.append(rgb.prepare_record(row, {}))
        if index % 50 == 0:
            print('NEW RGB CACHE', index, '/', len(additions), flush=True)
    segments = old_segments + [seg for record in records for seg in record['segments']]
    if not any(seg['windows'] for record in records for seg in record['segments']):
        raise RuntimeError('New reviewed sources produced no usable windows')
    if frozen(segments) != configuration['frozen_heldout_sha256']:
        raise RuntimeError('Original held-out segments changed')
    if len({seg['id'] for seg in segments}) != len(segments):
        raise ValueError('Duplicate segment identities')
    save(OUT / 'segments.json', segments)
    previous = read(OLD / 'audit.json')
    save(OUT / 'audit.json', {**previous, 'new_training_sources': len(additions),
         'new_training_segments': len(segments) - len(old_segments),
         'original_validation_test_unchanged': True, 'admission': configuration,
         'limits': previous['limits'] + ['New public footage uses reviewed original clip labels and intervals; no ESP32 domain acceptance.']})
    return rgb, segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / 'summary.json').exists():
            print('Completed experiment retained', flush=True)
            return
        try:
            save(RUN / 'status.json', {'stage': 'preparing_reviewed_new_material', 'pid': os.getpid()})
            rgb, segments = prepare()
            save(RUN / 'status.json', {'stage': 'prepared' if args.prepare_only else 'waiting_or_training', 'pid': os.getpid()})
            if not args.prepare_only:
                rgb.train(segments)
                summary = read(RUN / 'summary.json')
                save(RUN / 'status.json', {'stage': 'public_thresholds_met' if summary['public_thresholds_passed'] else 'finished_targets_unmet', 'pid': os.getpid()})
        except Exception as error:
            save(RUN / 'failure.json', {'type': type(error).__name__, 'message': str(error), 'pid': os.getpid()})
            raise


if __name__ == '__main__':
    main()
