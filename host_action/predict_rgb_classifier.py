"""Inspect the experimental five-class RGB classifier with a person-presence gate."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from rgb_classification import prepare_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--jsonl',required=True,type=Path)
    parser.add_argument('--device',default='0')
    parser.add_argument('--threshold',type=float,default=.7)
    args = parser.parse_args()
    if not 0<=args.threshold<=1:
        parser.error('Invalid threshold')
    if args.jsonl.exists():
        raise FileExistsError(args.jsonl)
    torch.set_num_threads(4)
    classifier = YOLO(str(args.checkpoint))
    if classifier.task!='classify' or set(classifier.names.values())!={'running','sitting','squatting','standing','walking'}:
        raise ValueError('This entry point requires the five-class public RGB checkpoint')
    pose = YOLO(str(Path(__file__).resolve().parent/'weights/yolo26n-pose.pt'))
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise ValueError('Cannot open source')
    args.jsonl.parent.mkdir(parents=True,exist_ok=True)
    import time
    remote = args.source.startswith(('http://','https://','rtsp://'))
    started = time.monotonic()
    next_sample = 0.
    count = 0
    with args.jsonl.open('x') as stream:
        while True:
            ok,image = cap.read()
            if not ok:
                break
            timestamp = time.monotonic()-started if remote else cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if timestamp<next_sample:
                continue
            next_sample=timestamp+.5
            person = pose.predict(image,device=args.device,imgsz=640,conf=.25,rect=False,verbose=False)[0]
            record = {'time_s':timestamp,'detected_people':len(person.boxes),'experimental':True,
                      'prediction':'unknown_no_single_person','raw_label':None,'uncalibrated_softmax':None}
            if len(person.boxes)==1:
                result=classifier.predict(prepare_rgb(image),device=args.device,imgsz=224,verbose=False)[0]
                label=classifier.names[result.probs.top1]
                score=float(result.probs.top1conf)
                record.update(raw_label=label,uncalibrated_softmax=score,
                              prediction=label if score>=args.threshold else 'unknown_low_confidence')
            stream.write(json.dumps(record)+'\n')
            count+=1
    cap.release()
    print('Saved',count,'experimental predictions:',args.jsonl)


if __name__=='__main__':
    main()
