"""Download the HMDB51 lab release with verified resumable HTTP ranges."""
import concurrent.futures as cf
import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path

from download_urfall import fetch

ROOT = Path(__file__).resolve().parent / 'data/external/hmdb51'
BASE = 'https://huggingface.co/datasets/Serrelab/hmdb51/resolve/main/'
CHUNK = 16 * 1024**2


def chunk(url, start, end, size, path):
    length = end - start + 1
    if path.exists() and path.stat().st_size == length:
        return
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            with urllib.request.urlopen(request, timeout=40) as response:
                expected = f'bytes {start}-{end}/{size}'
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise RuntimeError('Server did not honor exact byte range')
                temporary = path.with_suffix('.part')
                with temporary.open('wb') as stream:
                    shutil.copyfileobj(response, stream, 1024**2)
            if temporary.stat().st_size != length:
                raise RuntimeError('Short range response')
            temporary.replace(path)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def main():
    items = json.loads((ROOT / 'file_inventory.json').read_text())
    results = []
    for item in items:
        name, size = item['path'], item['size']
        if name not in {'hmdb51_org.rar', 'test_train_splits.rar'}:
            continue
        dest, url = ROOT / name, BASE + name
        if not dest.exists() and size < CHUNK:
            fetch(url, dest, size)
        elif not dest.exists():
            pieces = ROOT / (name + '.chunks')
            pieces.mkdir(exist_ok=True)
            old = dest.with_suffix(dest.suffix + '.part')
            if old.exists():
                with old.open('rb') as stream:
                    for index in range(old.stat().st_size // CHUNK):
                        p = pieces / f'{index:04d}.bin'
                        if p.exists():
                            stream.seek(CHUNK, 1)
                        else:
                            p.write_bytes(stream.read(CHUNK))
            ranges = [(start, min(start + CHUNK, size) - 1,
                       pieces / f'{start//CHUNK:04d}.bin')
                      for start in range(0, size, CHUNK)]
            with cf.ThreadPoolExecutor(max_workers=8) as pool:
                tasks = [pool.submit(chunk, url + f'?part={start//CHUNK}', start, end, size, p)
                         for start, end, p in ranges]
                for index, task in enumerate(cf.as_completed(tasks), 1):
                    task.result()
                    if index % 5 == 0:
                        print(f'{name}: {index}/{len(tasks)} chunks verified', flush=True)
            assembled = dest.with_name(dest.name + '.assembled')
            with assembled.open('wb') as stream:
                for _, _, p in ranges:
                    with p.open('rb') as source:
                        shutil.copyfileobj(source, stream)
            assert assembled.stat().st_size == size
            with assembled.open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == item['lfs']['oid']
            assembled.replace(dest)
            shutil.rmtree(pieces)
            old.unlink(missing_ok=True)
        with dest.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert dest.stat().st_size == size and digest == item['lfs']['oid']
        results.append({'file': name, 'bytes': size, 'sha256': digest, 'url': url,
                        'publisher_hash_verified': True})
        (ROOT / 'download_manifest.json').write_text(json.dumps({
            'source': 'https://serre.lab.brown.edu/hmdb51.html',
            'license': 'CC BY 4.0 per current official HMDB51 page', 'files': results}, indent=2))
        print('VERIFIED', name, flush=True)


if __name__ == '__main__':
    main()
