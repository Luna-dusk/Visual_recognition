"""Offline/explicit-URL inspection of the merged RGB and temporal models."""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from action_baseline import ActionNet, body_only, pose_features
from prepare_merged_actions import BASE, OUT, compatible_video, read, square


def crop_person(image,box):
    pad=(box[2:]-box[:2])*.15
    left,top=np.maximum(0,box[:2]-pad).astype(int)
    right,bottom=np.minimum([image.shape[1],image.shape[0]],box[2:]+pad).astype(int)
    return square(image[top:bottom,left:right])


def trailing_window(times,features,steps):
    """Resample observed history without imposing training-label boundaries.

    Real 25/29.9 FPS frames differ slightly from a nominal 10 Hz grid. Nearest
    observations may precede the nominal start by <75 ms, but never the current
    decision time; strict label-segment bounds are inappropriate for this stream.
    """
    times=np.asarray(times);features=np.asarray(features)
    if len(times)<steps:return None
    targets=times[-1]-(steps-1)/10+np.arange(steps)/10
    indices=np.abs(times[:,None]-targets).argmin(axis=0)
    if len(np.unique(indices))!=steps or (np.abs(times[indices]-targets)>.075).any():return None
    window=features[indices]
    if window[:,55].mean()<.7:return None
    return body_only(window)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--rgb',type=Path,default=BASE/'data/runs/merged_rgb_20261017/weights/best.pt')
    parser.add_argument('--temporal',type=Path,default=BASE/'data/runs/merged_temporal_20261017/action_baseline.pt')
    parser.add_argument('--jsonl',type=Path,required=True)
    parser.add_argument('--threshold',type=float,default=.7)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--max-seconds',type=float)
    args=parser.parse_args()
    if not 0<=args.threshold<=1:parser.error('Invalid threshold')
    if args.jsonl.exists():raise FileExistsError(args.jsonl)
    torch.set_num_threads(4)
    checkpoint=torch.load(args.temporal,map_location='cpu',weights_only=True)
    if checkpoint['sample_hz']!=10 or checkpoint['pose_rect'] or checkpoint['feature_mode']!='body_only':
        raise ValueError('Unexpected preprocessing in checkpoint')
    temporal=ActionNet(len(checkpoint['labels'])).to(args.device)
    temporal.load_state_dict(checkpoint['state_dict']);temporal.eval()
    classifier=YOLO(str(args.rgb));pose=YOLO(str(BASE/'weights/yolo26n-pose.pt'))
    remote=args.source.startswith(('http://','https://','rtsp://'))
    source=args.source
    if not remote and Path(source).suffix.lower()=='.avi':
        original=str(Path(source).resolve())
        match=next((r for r in read(OUT/'prepared.json')
                    if r['dataset']=='Weizmann' and r['source']==original),None)
        if match:source=compatible_video(match)
    cap=cv2.VideoCapture(source)
    if not cap.isOpened():raise ValueError('Cannot open source')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not remote and (not np.isfinite(fps) or fps<=0):raise ValueError('Invalid fps')
    steps=checkpoint['window'];duration=(steps-1)/10
    times,features=deque(maxlen=steps+5),deque(maxlen=steps+5)
    previous=None;frame=0;next_sample=0.;next_output=duration;started=time.monotonic();count=0
    args.jsonl.parent.mkdir(parents=True,exist_ok=True)
    try:
        with args.jsonl.open('x') as output:
            while True:
                ok,image=cap.read()
                if not ok:break
                timestamp=time.monotonic()-started if remote else frame/fps;frame+=1
                if args.max_seconds is not None and timestamp>args.max_seconds:break
                if timestamp+1e-6<next_sample:continue
                while next_sample<=timestamp+1e-6:next_sample+=.1
                result=pose.predict(image,device=args.device,imgsz=640,conf=.25,rect=False,verbose=False)[0]
                value,previous=pose_features(result,previous)
                times.append(timestamp);features.append(value)
                if timestamp+1e-6<next_output:continue
                next_output=timestamp+.3
                row={'time_s':timestamp,'detected_people':len(result.boxes),'experimental':True,
                    'posture':'unknown_no_unique_person','action':'unknown_insufficient_pose',
                    'raw_posture':None,'raw_action':None,'posture_score':None,'action_score':None}
                # RGB needs a person box, not successful skeleton keypoints.
                if len(result.boxes)==1:
                    crop=crop_person(image,result.boxes.xyxy[0].cpu().numpy())
                    rgb=classifier.predict(crop,device=args.device,imgsz=224,verbose=False)[0]
                    label=classifier.names[rgb.probs.top1];score=float(rgb.probs.top1conf)
                    row.update(raw_posture=label,posture_score=score,
                        posture=label if score>=args.threshold else 'unknown_low_confidence')
                window=trailing_window(times,features,steps)
                if window is not None:
                    batch=torch.from_numpy(window)[None].to(args.device)
                    with torch.no_grad():prob=temporal(batch).softmax(1)[0]
                    index=int(prob.argmax());score=float(prob[index]);label=checkpoint['labels'][index]
                    row.update(raw_action=label,action_score=score,
                        action=label if score>=args.threshold else 'unknown_low_confidence')
                # Missing pose is unknown; never assert no human from a missing detection.
                output.write(json.dumps(row,ensure_ascii=False)+'\n');count+=1
    finally:cap.release()
    print('Saved',count,'experimental predictions:',args.jsonl)


if __name__=='__main__':main()
