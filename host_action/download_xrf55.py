"""Fetch a selected RGB subset from the XRF55 authors' public Kaggle release."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path

from download_urfall import fetch

ROOT = Path(__file__).resolve().parent / 'data/external/xrf55'
API = 'https://www.kaggle.com/api/v1/datasets'
DATASET = 'airslab2020/xrf55-rgb-depth-ir'
ACTIONS = {23: 'body_weight_squats', 33: 'falling_on_floor', 35: 'running',
           36: 'sitting_down', 37: 'standing_up', 39: 'walking'}


def inventory():
    pages = ROOT / 'listing_pages'
    pages.mkdir(parents=True, exist_ok=True)
    token, index, files = '', 0, []
    while True:
        path = pages / f'{index:03d}.json'
        if not path.exists():
            query = urllib.parse.urlencode({'pageSize': 200, 'pageToken': token})
            fetch(f'{API}/list/{DATASET}?{query}', path)
        page = json.loads(path.read_text())
        if page.get('hasErrorMessage'):
            raise RuntimeError(page['errorMessage'])
        files.extend({'name': v['name'], 'bytes': v['totalBytes']}
                     for v in page['datasetFiles'])
        next_token = page.get('nextPageToken', '')
        if not next_token:
            break
        if next_token == token:
            raise RuntimeError('Pagination did not advance')
        token, index = next_token, index + 1
        if index % 10 == 0:
            print(f'Inventory: {len(files)} files listed', flush=True)
    if len({v['name'] for v in files}) != len(files):
        raise RuntimeError('Duplicate file names in inventory')
    (ROOT / 'full_inventory.json').write_text(json.dumps(files, indent=2))
    selected = []
    for item in files:
        match = re.fullmatch(r'rgb_public__scene(\d+)__(\d+)/rgb_public/scene\1/\2/\2_(\d+)/\2_\3_(\d+)\.mkv', item['name'])
        if match and int(match[3]) in ACTIONS:
            selected.append({**item, 'scene': int(match[1]), 'subject': int(match[2]),
                             'action_id': int(match[3]), 'repetition': int(match[4]),
                             'label': ACTIONS[int(match[3])]})
    (ROOT / 'download_plan.json').write_text(json.dumps(selected, indent=2))
    return selected


def download(item):
    relative = Path(item['name'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe remote path')
    dest = ROOT / 'videos' / relative
    url = f'{API}/download/{DATASET}?' + urllib.parse.urlencode(
        {'fileName': item['name'], 'datasetVersionNumber': 6, 'raw': 'true'})
    fetch(url, dest, item['bytes'])
    with dest.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    with dest.open('rb') as stream:
        if stream.read(4) != b'\x1aE\xdf\xa3':
            raise ValueError(f'Not an MKV: {dest}')
    return {**item, 'path': str(dest.relative_to(ROOT)), 'sha256': digest,
            'url': url}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repetitions', type=int, nargs='+', default=[1, 5, 10, 15, 20])
    parser.add_argument('--workers', type=int, choices=range(1, 17), default=16)
    args = parser.parse_args()
    if any(v < 1 or v > 20 for v in args.repetitions):
        parser.error('Repetitions must be between 1 and 20')
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = ROOT / 'download_plan.json'
    items = json.loads(plan.read_text()) if plan.exists() else inventory()
    items = [v for v in items if v['repetition'] in args.repetitions]
    (ROOT / 'selected_plan.json').write_text(json.dumps(items, indent=2))
    if not items:
        raise RuntimeError('Empty selection')
    total = sum(v['bytes'] for v in items)
    remaining = sum(v['bytes'] for v in items
                    if not (ROOT / 'videos' / v['name']).exists())
    if shutil.disk_usage(ROOT).free < remaining + 10 * 1024**3:
        raise RuntimeError('Insufficient free space with 10 GiB reserve')
    print(f'Downloading {len(items)} videos, {total/1024**3:.2f} GiB', flush=True)
    good, bad = [], []
    started = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(download, v): v for v in items}
        for task in cf.as_completed(tasks):
            try:
                good.append(task.result())
            except Exception as error:
                bad.append({'name': tasks[task]['name'], 'error': str(error)})
                print('FAILED', bad[-1], flush=True)
            if (len(good) + len(bad)) % 50 == 0 or len(good) + len(bad) == len(items):
                report = {'dataset': DATASET, 'version': 6,
                          'github': 'https://github.com/airslab2020/XRF55-repo',
                          'license': 'CC BY-NC 4.0 per release README',
                          'selected_repetitions': sorted(set(args.repetitions)),
                          'actions': ACTIONS, 'expected_files': len(items),
                          'completed': len(good), 'bytes': sum(v['bytes'] for v in good),
                          'files': sorted(good, key=lambda v: v['name']), 'failures': bad}
                target = ROOT / 'download_manifest.json'
                temporary = target.with_suffix('.tmp')
                temporary.write_text(json.dumps(report, indent=2))
                temporary.replace(target)
                print(f'{len(good)}/{len(items)} verified, {len(bad)} failed, '
                      f'{report["bytes"]/1024**3:.2f} GiB, {time.monotonic()-started:.0f}s', flush=True)
    if bad:
        raise SystemExit('Some files failed; rerun to retry')
    print('COMPLETE: byte counts, MKV headers and local SHA256 recorded', flush=True)


if __name__ == '__main__':
    main()
