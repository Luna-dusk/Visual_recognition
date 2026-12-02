"""Create annotated-contact previews for candidate lying/stomachache intervals."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent/'data/external/astime'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--additional',action='store_true')
    args=parser.parse_args()
    out=ROOT/('review_additional' if args.additional else 'review');out.mkdir(exist_ok=True);index=[]
    plan=ROOT/('additional_video_plan.json' if args.additional else 'video_download_plan.json')
    for row in json.loads(plan.read_text()):
        path=ROOT/row['path']
        if not path.exists():continue
        with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=row['lfs']['oid']:raise ValueError('Unverified candidate file')
        capture=cv2.VideoCapture(str(path));canvas=np.full((len(row['intervals'])*260,3*420,3),245,np.uint8)
        for i,e in enumerate(row['intervals']):
            start=e['timestamp']+1;end=e['end_time']-.5
            if end<=start:continue
            times=np.linspace(start,end,3).tolist()
            for j,t in enumerate(times):
                capture.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,im=capture.read()
                if ok:canvas[i*260+24:(i+1)*260,j*420:(j+1)*420]=cv2.resize(im,(420,236))
                cv2.putText(canvas,f'{path.stem} #{i} {t:.2f}s',(j*420+4,i*260+18),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
            index.append({'id':path.stem+':'+str(i),'source':str(path),'subject':path.stem.split('_')[0],
                          'split':path.parent.parent.name,'event':e,'sample_times':times,
                          'candidate_start_s':start,'candidate_end_s':end})
        capture.release();cv2.imwrite(str(out/(path.stem+'.jpg')),canvas)
    (out/'index.json').write_text(json.dumps(index,indent=2))
    print('PREVIEWED',len(index),'candidate intervals',flush=True)


if __name__=='__main__':main()
