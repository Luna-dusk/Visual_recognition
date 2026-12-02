"""Fetch additional public RGB footage without changing frozen experiments.

New footage is staged for annotation review, not automatically admitted to a
training run. XRF55 additions use only subjects already assigned to training.
SPHAR blob identities are pinned to the official Git tree. In particular its
`falling/okutama_*_Lying_*` clips are not labelled as falling transitions.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.parse

from download_urfall import fetch

BASE = Path(__file__).resolve().parent
ROOT = BASE / 'data/external/expansion_20261018'
FROZEN = BASE / 'data/prepared/rgb_video_20261017/source_manifest.json'


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def make_plan():
    previous = read(FROZEN)
    train_subjects = {int(row['group'].rsplit('_', 1)[1]) for row in previous
                      if row['dataset'] == 'XRF55' and row['split'] == 'train'}
    held_subjects = {int(row['group'].rsplit('_', 1)[1]) for row in previous
                     if row['dataset'] == 'XRF55' and row['split'] != 'train'}
    assert not train_subjects & held_subjects
    rows = []
    for item in read(BASE / 'data/external/xrf55/download_plan.json'):
        if item['subject'] not in train_subjects or item['action_id'] not in {23, 35, 39}:
            continue
        if (BASE / 'data/external/xrf55/videos' / item['name']).exists():
            continue
        query = urllib.parse.urlencode({'fileName': item['name'], 'datasetVersionNumber': 6, 'raw': 'true'})
        rows.append({**item, 'dataset': 'XRF55', 'relative_path': 'XRF55/' + item['name'],
                     'url': 'https://www.kaggle.com/api/v1/datasets/download/airslab2020/xrf55-rgb-depth-ir?' + query,
                     'proposed_label': {23: 'squatting', 35: 'running', 39: 'walking'}[item['action_id']],
                     'group': f"xrf55_subject_{item['subject']:02d}", 'split': 'train',
                     'label_basis': 'Publisher repetition label. Squat cycles contain upright phases; temporal boundaries require review.',
                     'license': 'CC BY-NC 4.0', 'source': 'https://github.com/airslab2020/XRF55-repo'})
    tree = read(ROOT / 'sphar_tree.json')
    buckets = defaultdict(list)
    for item in tree['videos']:
        parts = Path(item['path']).parts
        folder, name = parts[1], parts[-1]
        origin = name.split('_', 1)[0]
        if folder in {'walking', 'running'} and origin in {'ucarg', 'okutama', 'virat'}:
            label = folder
        elif folder == 'neutral' and origin == 'okutama' and '_Standing_' in name:
            label = 'standing'
        else:
            continue
        buckets[(label, origin)].append(item)
    for (label, origin), candidates in sorted(buckets.items()):
        # Fixed sample by source before any new model result; retain diverse views.
        cap = 250 if label != 'running' else 400
        candidates.sort(key=lambda item: hashlib.sha256(item['path'].encode()).hexdigest())
        for item in candidates[:cap]:
            name = Path(item['path']).name
            if origin == 'okutama':
                group = 'okutama_recording_' + name.split('_')[1]
            elif origin == 'ucarg':
                group = 'ucarg_subject_' + name.split('_')[1]
            else:
                group = 'virat_recording_' + name.rsplit('_', 2)[0]
            rows.append({**item, 'dataset': 'SPHAR', 'origin': origin,
                         'relative_path': 'SPHAR/' + item['path'],
                         'url': f"https://raw.githubusercontent.com/AlexanderMelde/SPHAR-Dataset/{tree['commit']}/" + urllib.parse.quote(item['path']),
                         'commit': tree['commit'], 'proposed_label': label, 'group': group,
                         'split': 'train', 'label_basis': 'Publisher clip class; standing requires original Standing filename. No neutral-to-standing or lying-to-fall conversion.',
                         'license': {'okutama': 'CC BY-NC 3.0', 'ucarg': 'UCF-ARG research use', 'virat': 'VIRAT original terms'}[origin],
                         'source': 'https://github.com/AlexanderMelde/SPHAR-Dataset'})
    assert len({row['relative_path'] for row in rows}) == len(rows)
    held_groups = {row['group'] for row in previous if row['split'] != 'train'}
    assert not held_groups & {row['group'] for row in rows}
    return {'frozen_source_sha256': sha(FROZEN), 'rows': rows,
            'policy': 'Train-only staging; original val/test unchanged. All new footage awaits label/interval and duplicate review.',
            'excluded': ['SPHAR CASIA permission-only data', 'SPHAR CAVIAR already present',
                         'SPHAR neutral without explicit Standing', 'SPHAR falling clips named Lying',
                         'XRF55 held-out subjects and previously downloaded repetitions'],
            'counts': dict(Counter(row['dataset'] + '/' + row['proposed_label'] for row in rows))}


def download(row):
    relative = Path(row['relative_path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe video path')
    path = ROOT / 'videos' / relative
    if shutil.disk_usage(ROOT).free < 12 * 1024**3:
        raise RuntimeError('Keep at least 12 GiB free')
    fetch(row['url'], path, row.get('bytes'))
    size = path.stat().st_size
    if row.get('git_blob_sha1'):
        identity = hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as stream:
            while block := stream.read(1024**2):
                identity.update(block)
        if identity.hexdigest() != row['git_blob_sha1']:
            raise ValueError('Pinned publisher Git blob mismatch: ' + str(relative))
    with path.open('rb') as stream:
        header = stream.read(16)
    if row['dataset'] == 'XRF55' and header[:4] != b'\x1aE\xdf\xa3':
        raise ValueError('Expected MKV header')
    if row['dataset'] == 'SPHAR' and header[4:8] != b'ftyp':
        raise ValueError('Expected MP4 header')
    return {**row, 'local_path': str(path), 'downloaded_bytes': size, 'sha256': sha(path),
            'publisher_content_verified': bool(row.get('git_blob_sha1')),
            'status': 'downloaded_pending_annotation_review', 'admitted_to_training': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = ROOT / 'plan.json'
        plan = read(plan_path) if plan_path.exists() else make_plan()
        if plan['frozen_source_sha256'] != sha(FROZEN):
            raise RuntimeError('Original source manifest changed')
        save(plan_path, plan)
        rows = plan['rows']
        if args.smoke:
            rows = [next(row for row in rows if row['dataset'] == dataset and row['proposed_label'] == label)
                    for dataset, label in [('SPHAR', 'standing'), ('SPHAR', 'running'), ('SPHAR', 'walking'),
                                           ('XRF55', 'squatting'), ('XRF55', 'running'), ('XRF55', 'walking')]]
        report_path = ROOT / ('smoke_manifest.json' if args.smoke else 'download_manifest.json')
        good, bad = [], []
        previous = read(report_path) if report_path.exists() else {}
        verified = {row['relative_path']: row for row in previous.get('files', [])}
        pending = []
        for row in rows:
            cached = verified.get(row['relative_path'])
            if cached and Path(cached['local_path']).exists() and sha(Path(cached['local_path'])) == cached['sha256']:
                good.append(cached)
            else:
                pending.append(row)
        started = time.monotonic()
        def report():
            value = {'expected': len(rows), 'completed': len(good), 'failures': bad,
                     'downloaded_bytes': sum(row['downloaded_bytes'] for row in good),
                     'counts': dict(Counter(row['dataset'] + '/' + row['proposed_label'] for row in good)),
                     'files': sorted(good, key=lambda row: row['relative_path']),
                     'status': 'downloading', 'training_started': False}
            save(report_path, value)
            return value
        print('PLAN', len(rows), plan['counts'], flush=True)
        report()
        with ThreadPoolExecutor(args.workers) as pool:
            tasks = {pool.submit(download, row): row for row in pending}
            for task in as_completed(tasks):
                try:
                    good.append(task.result())
                except Exception as error:
                    bad.append({'relative_path': tasks[task]['relative_path'], 'error': str(error)})
                    print('FAILED', bad[-1], flush=True)
                if (len(good) + len(bad)) % 25 == 0 or len(good) + len(bad) == len(rows):
                    report()
                    print('PROGRESS',len(good),'/',len(rows),'failures',len(bad),'seconds',round(time.monotonic()-started),flush=True)
        value = report()
        value['status'] = 'download_complete_pending_review' if not bad else 'download_incomplete'
        save(report_path, value)
        if bad:
            raise SystemExit('Downloads incomplete; rerun retains verified files')
        print('FINISHED', len(good), value['downloaded_bytes'], flush=True)


if __name__ == '__main__':
    main()
