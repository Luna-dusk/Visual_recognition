"""Evaluate the frozen selected classifier on held-out keyframes and video groups."""
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from train_action import metrics

BASE = Path(__file__).resolve().parent


def summarize(rows, scores, labels):
    truth = np.array([labels.index(r['class']) for r in rows])
    prediction = scores.argmax(1)
    report = metrics(truth, prediction, len(labels))
    accepted = scores.max(1) >= .7
    report.update(samples=len(rows), threshold=.7, threshold_coverage=float(accepted.mean()),
                  correct_and_accepted_rate=float(((prediction==truth)&accepted).mean()))
    return report


def main():
    run = BASE / 'data/runs/darkact_yolo26n_cls_20261017'
    if (run/'evaluation.json').exists():
        raise FileExistsError('Keep the previous evaluation unchanged')
    model = YOLO(str(run/'weights/best.pt'))
    labels = [model.names[i] for i in range(len(model.names))]
    manifest = json.loads((BASE/'data/prepared/darkact_rgb_20261017/frame_manifest.json').read_text())
    torch.set_num_threads(4)
    report = {'labels':labels,'evaluation_scope':'Exploratory filename-date holdout; original capture sessions and actor identities unknown.',
              'preprocessing':'rgb_classification.prepare_rgb; prepared images already processed',
              'warning':'The top-5 score is always 100% for five classes and is not evidence of performance.'}
    for split in ['val','test']:
        rows = [r for r in manifest if r['split']==split]
        scores = []
        for index in range(0,len(rows),64):
            batch = [cv2.imread(r['image']) for r in rows[index:index+64]]
            results = model.predict(batch,imgsz=224,device=0,verbose=False)
            scores.extend(r.probs.data.cpu().numpy() for r in results)
        scores = np.stack(scores)
        frames = summarize(rows,scores,labels)
        grouped = defaultdict(list)
        for index,row in enumerate(rows):
            grouped[row['id']].append(index)
        videos, video_scores = [], []
        for group,indices in grouped.items():
            videos.append({k:v for k,v in rows[indices[0]].items() if k not in ['image','frame','time_s','pixel_sha256']})
            video_scores.append(scores[indices].mean(0))
        video_scores = np.stack(video_scores)
        report[split] = {'frames':frames,'videos':summarize(videos,video_scores,labels),
                         'video_predictions':[{**r,'prediction':labels[int(p.argmax())],
                                                'uncalibrated_softmax':float(p.max())} for r,p in zip(videos,video_scores)]}
        print(split,json.dumps({'frames':report[split]['frames'],'videos':report[split]['videos']}),flush=True)
    black = np.zeros((320,320,3),np.uint8)
    r = model.predict(black,imgsz=224,device=0,verbose=False)[0]
    report['out_of_class_black_image'] = {'raw_class':labels[r.probs.top1],'uncalibrated_softmax':float(r.probs.top1conf),
                                         'note':'No human is present; these are classifier outputs, not ground-truth actions.'}
    (run/'evaluation.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
