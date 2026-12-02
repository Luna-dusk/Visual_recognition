"""Download public posture data with fixed hashes, resume, and bounded parallelism."""
import concurrent.futures as cf
import hashlib
import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from download_hmdb51 import chunk

ROOT = Path(__file__).resolve().parent / 'data/external/expansion_20261017'
CHUNK = 16 * 1024**2


def download(name, url, size, algorithm, digest, provenance):
    dest = ROOT / name
    if not dest.exists():
        parts = ROOT / (name + '.chunks')
        parts.mkdir(exist_ok=True)
        ranges = [(s, min(s+CHUNK, size)-1, parts/f'{s//CHUNK:04d}.bin')
                  for s in range(0, size, CHUNK)]
        with cf.ThreadPoolExecutor(6) as pool:
            futures = [pool.submit(chunk, url + ('&' if '?' in url else '?') +
                                   f'part={s//CHUNK}', s, e, size, p) for s,e,p in ranges]
            for i, future in enumerate(cf.as_completed(futures), 1):
                future.result()
                if i % 8 == 0 or i == len(futures):
                    print(f'{name}: {i}/{len(futures)} ranges verified', flush=True)
        assembled = dest.with_suffix('.assembled')
        with assembled.open('wb') as out:
            for _,_,p in ranges:
                with p.open('rb') as source:
                    shutil.copyfileobj(source, out)
        if assembled.stat().st_size != size:
            raise ValueError('Assembled byte count mismatch')
        with assembled.open('rb') as stream:
            if hashlib.file_digest(stream, algorithm).hexdigest() != digest:
                raise ValueError('Publisher hash mismatch')
        assembled.replace(dest)
        shutil.rmtree(parts)
    with dest.open('rb') as stream:
        actual = hashlib.file_digest(stream, algorithm).hexdigest()
    if dest.stat().st_size != size or actual != digest:
        raise ValueError('Existing archive failed verification')
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip():
            raise ValueError('Archive CRC failure')
        members = [{'path': i.filename, 'bytes': i.file_size, 'crc': i.CRC}
                   for i in archive.infolist() if not i.is_dir()]
    (ROOT/(name+'.inventory.json')).write_text(json.dumps(members, indent=2))
    (ROOT/(name+'.verified.json')).write_text(json.dumps({
        'url': url, 'bytes': size, algorithm: digest, 'archive_crc_verified': True,
        'provenance': provenance, 'members': len(members)}, ensure_ascii=False, indent=2))
    print(f'VERIFIED {name}: {len(members)} members', flush=True)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(ROOT).free < 15 * 1024**3:
        raise RuntimeError('Less than 15 GiB free')
    info = json.loads((ROOT/'polar_info.json').read_text())
    polar = next(v for v in json.loads((ROOT/'polar_hf_tree.json').read_text()) if v['path']=='POLAR.zip')
    tasks = [
        ('POLAR.zip', f"https://huggingface.co/datasets/sayantan47/POLAR-Posture-Level-Action-Recognition-Dataset/resolve/{info['sha']}/POLAR.zip",
         polar['size'], 'sha256', polar['lfs']['oid'],
         {'primary':'https://data.mendeley.com/datasets/hvnsh7rwz7/1',
          'license':'CC BY 4.0 at primary dataset page',
          'mirror_commit':info['sha'], 'primary_archive_checksum_verified':False}),
        ('GMDCSA24-v2.1.zip', 'https://zenodo.org/records/13354453/files/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-v2.1.zip?download=1',
         1107545615, 'md5', '3d36f2c5c1a666b99639e4e9fd843efb',
         {'primary':'https://zenodo.org/records/13354453', 'license':'CC BY 4.0',
          'publisher_full_archive_checksum_verified':True})]
    with cf.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda args: download(*args), tasks))


if __name__ == '__main__':
    main()
