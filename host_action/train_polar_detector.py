"""RGB posture detector trained on audited per-person POLAR annotations."""
import json
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

BASE=Path(__file__).resolve().parent
DATA=BASE/'data/prepared/polar_boxes_20261017'
RUN=BASE/'data/runs/polar_detector_20261017'


def person_accuracy(model,split,imgsz=512,device=0):
    """Count every annotated person, including missed detections, at fixed thresholds."""
    rows=[r for r in json.loads((DATA/'manifest.json').read_text()) if r['split']==split]
    names=[model.names[i] for i in range(len(model.names))];matrix=np.zeros((len(names),len(names)+1),int)
    extra_predictions=0;details=[]
    for start in range(0,len(rows),32):
        batch=rows[start:start+32]
        results=model.predict([r['prepared_file'] for r in batch],imgsz=imgsz,device=device,
                              conf=.25,iou=.7,batch=32,verbose=False)
        for row,result in zip(batch,results):
            h,w=result.orig_shape
            gt=[]
            for c,x,y,bw,bh in row['boxes']:
                gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
            gt=np.asarray(gt,float);pred=result.boxes.xyxy.cpu().numpy();classes=result.boxes.cls.cpu().numpy().astype(int)
            assigned={};used=set()
            if len(pred):
                lt=np.maximum(gt[:,None,:2],pred[None,:,:2]);rb=np.minimum(gt[:,None,2:],pred[None,:,2:])
                intersection=np.maximum(rb-lt,0).prod(2)
                union=(gt[:,2:]-gt[:,:2]).prod(1)[:,None]+(pred[:,2:]-pred[:,:2]).prod(1)[None,:]-intersection
                iou=intersection/np.maximum(union,1e-9)
                for flat in np.argsort(-iou.ravel()):
                    gi,pi=np.unravel_index(flat,iou.shape)
                    if iou[gi,pi]<.5:break
                    if gi not in assigned and pi not in used:assigned[gi]=pi;used.add(pi)
            for gi,box in enumerate(row['boxes']):
                truth=int(box[0]);predicted=int(classes[assigned[gi]]) if gi in assigned else len(names)
                matrix[truth,predicted]+=1
            extra_predictions+=len(pred)-len(used)
            details.append({'source':row['source'],'gt':len(gt),'matched':len(assigned),
                            'extra_predictions':len(pred)-len(used)})
        if start%1024==0:print('PERSON EVALUATION',split,start,len(rows),flush=True)
    support=matrix.sum(1);correct=matrix[:,:len(names)].diagonal()
    report={'split':split,'images':len(rows),'annotated_people':int(support.sum()),
        'accuracy_including_missed_detections':float(correct.sum()/support.sum()),
        'confusion_matrix':matrix.tolist(),'rows':names,'columns':names+['unknown/missed'],
        'per_class':{name:{'support':int(support[i]),'recall':float(correct[i]/support[i]) if support[i] else None} for i,name in enumerate(names)},
        'unmatched_extra_predictions':extra_predictions,'thresholds':{'confidence':.25,'match_iou':.5,'nms_iou':.7},
        'acceptance_passed':False,'reason':'Broad lying and static action images do not cover seven target video actions or ESP32 footage.',
        'image_details':details}
    (RUN/(split+'_person_accuracy.json')).write_text(json.dumps(report,indent=2))
    print(split,'accuracy including misses',report['accuracy_including_missed_detections'],flush=True)
    return report


def main():
    if RUN.exists():raise FileExistsError('Keep previous run; choose a new run name')
    torch.set_num_threads(4)
    model=YOLO(str(BASE/'weights/yolo26n.pt'))
    model.train(data=str(DATA/'dataset.yaml'),project=str(RUN.parent),name=RUN.name,
        device=0,epochs=35,patience=8,imgsz=512,batch=16,workers=2,cache=False,
        seed=42,deterministic=True,optimizer='AdamW',lr0=.001,weight_decay=.0005,
        amp=True,plots=True,verbose=False,close_mosaic=5,mosaic=.5,mixup=0.,
        degrees=5,translate=.1,scale=.3,fliplr=.5,flipud=0.)
    best=YOLO(str(RUN/'weights/best.pt'))
    for split in ['val','test']:
        result=best.val(data=str(DATA/'dataset.yaml'),split=split,device=0,imgsz=512,batch=16,
                        workers=2,plots=True,project=str(RUN),name=split+'_evaluation')
        (RUN/(split+'_metrics.json')).write_text(json.dumps({
            'metrics':result.results_dict,'names':result.names,
            'dataset_audit':str(DATA/'audit.json'),
            'warning':'Posture detection mAP is not video action accuracy; no fine prone/curled or fall-event labels.'},indent=2))
        person_accuracy(best,split)
    print('FINISHED',RUN/'weights/best.pt',flush=True)


if __name__=='__main__':main()
