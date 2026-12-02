"""Fetch original ASTime labels and a small subject-stratified rare-pose video batch."""
import concurrent.futures as cf
import hashlib
import json
import urllib.parse
from collections import defaultdict
from pathlib import Path

from download_urfall import fetch

ROOT=Path(__file__).resolve().parent/'data/external/astime'


def main():
    info=json.loads((ROOT/'info.json').read_text());tree=json.loads((ROOT/'tree.json').read_text())
    base=f"https://huggingface.co/datasets/Jambo1988/ASTime/resolve/{info['sha']}/"
    def get(row):
        path=ROOT/row['path'];fetch(base+urllib.parse.quote(row['path'],safe='/'),path,row['size'])
        with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        if 'lfs' in row:
            if sha!=row['lfs']['oid']:raise ValueError('LFS SHA256 mismatch')
        else:
            b=path.read_bytes()
            if hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=row['oid']:raise ValueError('Git blob mismatch')
        return {'path':row['path'],'bytes':path.stat().st_size,'sha256':sha,'publisher_hash_verified':True}
    missing=[r for r in tree if '/annotation_validation_labels/' in r['path'] and r['path'].endswith('.json')]
    with cf.ThreadPoolExecutor(4) as pool:list(pool.map(get,missing))
    videos={Path(r['path']).stem:r for r in tree if r['path'].lower().endswith('.mp4')}
    groups=defaultdict(list)
    for annotation in ROOT.glob('Annotations/**/*.json'):
        if 'captioned' in str(annotation):continue
        key,events=next(iter(json.loads(annotation.read_text()).items()))
        rare=[e for e in events if e['text']=='lying, stomachache' and e['flag']==0]
        if rare and key in videos:groups[key.split('_')[0]].append({**videos[key],'intervals':rare,'annotation':str(annotation)})
    plan=[min(rows,key=lambda r:r['size']) for actor,rows in sorted(groups.items())]
    (ROOT/'video_download_plan.json').write_text(json.dumps(plan,indent=2))
    print('PLAN',len(plan),'videos',sum(r['size'] for r in plan),'bytes',flush=True)
    results=[]
    with cf.ThreadPoolExecutor(4) as pool:
        for row in pool.map(get,plan):
            results.append(row);print('VERIFIED',row['path'],row['bytes'],flush=True)
            (ROOT/'download_manifest.json').write_text(json.dumps({'source':'https://huggingface.co/datasets/Jambo1988/ASTime',
                'commit':info['sha'],'license':'CC BY-NC 4.0',
                'selection':'One smallest video with unflagged lying, stomachache transition per available subject; visual review required before curled label.',
                'files':results},indent=2))


if __name__=='__main__':main()
