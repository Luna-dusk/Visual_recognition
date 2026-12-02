"""Download official UR Fall RGB archives without changing existing training data."""
import concurrent.futures as cf
import argparse
import hashlib
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'data/external/urfall'
SOURCE = 'https://fenix.ur.edu.pl/~mkepski/ds/uf.html'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == 'a' and 'href' in d:
            self.links.append(urllib.parse.urljoin(SOURCE, d['href']))


def fetch(url, dest, expected=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected is None or dest.stat().st_size == expected:
            return
        raise ValueError(f'Existing file size mismatch: {dest}')
    part = dest.with_name(dest.name + '.part')
    if expected is not None and part.exists() and part.stat().st_size == expected:
        part.rename(dest)
        return
    for attempt in range(3):
        try:
            offset = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
            with urllib.request.urlopen(req, timeout=30) as response:
                append = offset > 0 and response.status == 206
                if append:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Unexpected response range')
                with part.open('ab' if append else 'wb') as stream:
                    shutil.copyfileobj(response, stream, 1024 * 1024)
            if expected is not None and part.stat().st_size != expected:
                raise ValueError(f'Incomplete download: {dest.name}')
            part.rename(dest)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def inspect(url):
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as response:
        return {'url': url, 'name': Path(urllib.parse.urlsplit(url).path).name,
                'bytes': int(response.headers['Content-Length'])}


def download(item):
    dest = ROOT / ('rgb_archives' if item['name'].endswith('.zip') else 'metadata') / item['name']
    fetch(item['url'], dest, item['bytes'])
    with dest.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = {**item, 'path': str(dest.relative_to(ROOT)), 'sha256': digest}
    if dest.suffix == '.zip':
        with zipfile.ZipFile(dest) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f'ZIP CRC failed: {dest.name}/{bad}')
            images = [v for v in archive.infolist() if not v.is_dir() and v.filename.lower().endswith('.png')]
            if not images:
                raise ValueError(f'No PNG frames: {dest}')
            result['png_frames'] = len(images)
            result['uncompressed_bytes'] = sum(v.file_size for v in archive.infolist())
            sequence = re.match(r'(fall|adl)-(\d+)', dest.name).group(0)
            result['sequence_group'] = sequence
            result['camera'] = re.search(r'cam\d', dest.name).group(0)
    return result


def main():
    parser_args = argparse.ArgumentParser(description=__doc__)
    parser_args.add_argument('--workers', type=int, default=4, choices=range(1, 9))
    args = parser_args.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    page = ROOT / 'official_source.html'
    fetch(SOURCE, page)
    parser = Links()
    parser.feed(page.read_text())
    urls = sorted(set(u for u in parser.links if re.search(r'(?:cam[01]-rgb\.zip|(?:fall|adl)-\d+-(?:data|acc)\.csv|urfall-cam0-(?:falls|adls)\.csv)$', u)))
    assert sum(u.endswith('.zip') for u in urls) == 100, 'Unexpected official RGB archive inventory'
    plan_path = ROOT / 'download_plan.json'
    cached_plan = json.loads(plan_path.read_text()) if plan_path.exists() else []
    if {v['url'] for v in cached_plan} == set(urls):
        items = cached_plan
        print(f'Resuming {len(items)} files from saved official inventory...', flush=True)
    else:
        print(f'Checking {len(urls)} official files...', flush=True)
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            items = list(pool.map(inspect, urls))
    total = sum(v['bytes'] for v in items)
    free = shutil.disk_usage(ROOT).free
    if free < total + 10 * 1024**3:
        raise RuntimeError(f'Insufficient disk space: need {total} plus 10 GiB reserve')
    (ROOT / 'download_plan.json').write_text(json.dumps(items, indent=2))
    print(f'Downloading {total / 1024**3:.2f} GiB; free {free / 1024**3:.1f} GiB', flush=True)
    completed, failures = [], []
    started = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, item): item for item in items}
        for future in cf.as_completed(futures):
            item = futures[future]
            try:
                result = future.result()
                completed.append(result)
                size = sum(v['bytes'] for v in completed)
                print(f"[{len(completed)}/{len(items)}] {item['name']} verified; {size / 1024**3:.2f} GiB; {time.monotonic()-started:.0f}s", flush=True)
            except Exception as error:
                failures.append({'url': item['url'], 'error': str(error)})
                print(f"FAILED {item['name']}: {error}", flush=True)
            report = {'source': SOURCE, 'license': 'CC BY-NC-SA 4.0; non-commercial academic use',
                      'selection': 'All 100 official RGB archives (30 fall sequences x 2 cameras; 40 ADLs x 1 camera), synchronization/accelerometer CSVs and original feature-label CSVs. No depth archives.',
                      'files': sorted(completed, key=lambda v: v['name']), 'failures': failures,
                      'expected_files': len(items), 'completed': len(completed),
                      'bytes': sum(v['bytes'] for v in completed),
                      'png_frames': sum(v.get('png_frames', 0) for v in completed)}
            (ROOT / 'download_manifest.json').write_text(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(f'{len(failures)} files failed; rerun to retain completed files and retry')
    print('COMPLETE: all downloads checked by size, SHA256 and ZIP CRC.', flush=True)


if __name__ == '__main__':
    main()
