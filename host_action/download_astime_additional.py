"""Download new rare-pose recording sessions, without treating stomachache as curled."""
import concurrent.futures as cf
import hashlib
import json
import urllib.parse
from pathlib import Path

from download_urfall import fetch
from prepare_merged_actions import save

ROOT = Path(__file__).resolve().parent / 'data/external/astime'


def main():
    info = json.loads((ROOT / 'info.json').read_text())
    tree = json.loads((ROOT / 'tree.json').read_text())
    videos = {Path(r['path']).stem: r for r in tree if r['path'].lower().endswith('.mp4')}
    # New sessions rather than another view of the same performance.
    wanted = ['P005_train_5-1', 'P006_train_10-1', 'P006_train_13-1', 'P011_train_1-1']
    plan = []
    for key in wanted:
        annotation = next(p for p in ROOT.glob('Annotations/**/*.json')
                          if p.stem == key and 'captioned' not in str(p))
        events = json.loads(annotation.read_text())[key]
        intervals = [e for e in events if e['text'] == 'lying, stomachache' and e['flag'] == 0]
        if not intervals:
            raise ValueError('Missing candidate annotation: ' + key)
        plan.append({**videos[key], 'annotation': str(annotation), 'intervals': intervals})
    save(ROOT / 'additional_video_plan.json', plan)
    base = f"https://huggingface.co/datasets/Jambo1988/ASTime/resolve/{info['sha']}/"

    def download(row):
        path = ROOT / row['path']
        fetch(base + urllib.parse.quote(row['path'], safe='/'), path, row['size'])
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != row['lfs']['oid']:
            raise ValueError('Publisher hash mismatch: ' + row['path'])
        return {'path': row['path'], 'bytes': path.stat().st_size,
                'sha256': digest, 'publisher_hash_verified': True}

    completed, failures = [], []
    with cf.ThreadPoolExecutor(2) as pool:
        futures = {pool.submit(download, row): row for row in plan}
        for future in cf.as_completed(futures):
            row = futures[future]
            try:
                completed.append(future.result())
                print('VERIFIED', row['path'], flush=True)
            except Exception as error:
                failures.append({'path': row['path'], 'error': str(error)})
                print('FAILED', failures[-1], flush=True)
            save(ROOT / 'additional_download_manifest.json', {
                'source': 'https://huggingface.co/datasets/Jambo1988/ASTime',
                'commit': info['sha'], 'license': 'CC BY-NC 4.0',
                'requires_visual_review': True, 'files': completed, 'failures': failures})
    if failures:
        raise RuntimeError('Some original candidate videos could not be downloaded')


if __name__ == '__main__':
    main()
