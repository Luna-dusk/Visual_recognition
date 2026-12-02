"""Fine-tune a real RGB YOLO classifier; evaluate source-grouped held-out crops."""
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler
from ultralytics import YOLO
from ultralytics.data.build import InfiniteDataLoader
from ultralytics.models.yolo.classify.train import ClassificationTrainer

from prepare_merged_actions import BASE, OUT, POSTURES, read, save

RUN = BASE/'data/runs/merged_rgb_20261017'


def sampling_weights(rows):
    counts=Counter((r['label'],r['group']) for r in rows)
    groups=Counter(label for label,group in counts)
    return [(0.25 if r['dataset']=='Synthetic' else 1.)/
            (counts[(r['label'],r['group'])]*groups[r['label']]) for r in rows]


class BalancedClassificationTrainer(ClassificationTrainer):
    def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
        if mode!='train':return super().get_dataloader(dataset_path,batch_size,rank,mode)
        dataset=self.build_dataset(dataset_path,mode)
        lookup={r['prepared_file']:r for r in read(OUT/'rgb_manifest.json')}
        rows=[lookup[str(sample[0])] for sample in dataset.samples]
        sampler=WeightedRandomSampler(sampling_weights(rows),len(rows),replacement=True,
                                      generator=torch.Generator().manual_seed(42))
        return InfiniteDataLoader(dataset,batch_size=batch_size,sampler=sampler,
            num_workers=self.args.workers,pin_memory=True,generator=torch.Generator().manual_seed(42))


def score(truth,prediction,labels):
    matrix=np.zeros((len(labels),len(labels)),int)
    for a,b in zip(truth,prediction):matrix[labels.index(a),labels.index(b)]+=1
    support=matrix.sum(1);chosen=matrix.sum(0);tp=matrix.diagonal()
    p=np.divide(tp,chosen,out=np.zeros(len(labels)),where=chosen>0)
    r=np.divide(tp,support,out=np.zeros(len(labels)),where=support>0)
    f=np.divide(2*p*r,p+r,out=np.zeros(len(labels)),where=p+r>0)
    return {'samples':int(support.sum()),'accuracy':float(tp.sum()/support.sum()) if support.sum() else None,
        'macro_f1_supported_classes':float(f[support>0].mean()) if (support>0).any() else None,
        'confusion_matrix':matrix.tolist(),'per_class':{label:{'support':int(support[i]),
          'precision':float(p[i]) if support[i] else None,'recall':float(r[i]) if support[i] else None,
          'f1':float(f[i]) if support[i] else None} for i,label in enumerate(labels)}}


def evaluate(model,rows):
    labels=[model.names[i] for i in range(len(model.names))];probs=[]
    for start in range(0,len(rows),64):
        results=model.predict([r['prepared_file'] for r in rows[start:start+64]],device=0,
                              imgsz=224,batch=64,verbose=False)
        probs.extend(r.probs.data.cpu().numpy() for r in results)
    predicted=[labels[int(p.argmax())] for p in probs]
    result=score([r['label'] for r in rows],predicted,labels)
    by_clip=defaultdict(list)
    for i,row in enumerate(rows):by_clip[(row['source'],row['label'])].append(i)
    clips=[]
    for (source,label),indices in by_clip.items():
        average=np.mean([probs[i] for i in indices],axis=0);first=rows[indices[0]]
        clips.append({'source':source,'dataset':first['dataset'],'group':first['group'],
            'label':label,'prediction':labels[int(average.argmax())],'images':len(indices)})
    result['source_label_metrics']=score([r['label'] for r in clips],[r['prediction'] for r in clips],labels)
    result['by_dataset']={d:score([r['label'] for r in clips if r['dataset']==d],
                                 [r['prediction'] for r in clips if r['dataset']==d],labels)
                          for d in sorted({r['dataset'] for r in clips})}
    result['source_label_predictions']=clips
    result['image_predictions']=[{**row,'prediction':p,'uncalibrated_score':float(prob.max())}
                                  for row,p,prob in zip(rows,predicted,probs)]
    return result


def main():
    if RUN.exists():raise FileExistsError('Previous run retained; choose another run directory')
    rows=read(OUT/'rgb_manifest.json');train=[r for r in rows if r['split']=='train']
    if set(r['label'] for r in train)!=set(POSTURES):raise ValueError('Missing training class')
    groups=defaultdict(set)
    for r in rows:groups[r['group']].add(r['split'])
    if any(len(s)>1 for s in groups.values()):raise ValueError('Source-group leakage')
    torch.set_num_threads(4)
    model=YOLO(str(BASE/'weights/yolo26n-cls.pt'))
    model.train(trainer=BalancedClassificationTrainer,data=str(OUT/'rgb_postures'),
        project=str(RUN.parent),name=RUN.name,exist_ok=False,device=0,
        epochs=60,patience=12,imgsz=224,batch=32,workers=2,
        optimizer='AdamW',lr0=.0005,weight_decay=.01,seed=42,deterministic=True,
        amp=False,scale=0.,fliplr=.5,flipud=0.,auto_augment=None,erasing=.05,
        hsv_h=0.,hsv_s=.2,hsv_v=.3,cache=False,plots=True,verbose=False)
    model=YOLO(str(RUN/'weights/best.pt'))
    report={'labels':[model.names[i] for i in range(len(model.names))],
        'training_images':len(train),'training_by_class':dict(Counter(r['label'] for r in train)),
        'training_by_dataset':dict(Counter(r['dataset'] for r in train)),
        'validation':evaluate(model,[r for r in rows if r['split']=='val']),
        'test':evaluate(model,[r for r in rows if r['split']=='test']),
        'local_diagnostic':evaluate(model,[r for r in rows if r['split']=='diagnostic']),
        'preprocessing':read(OUT/'rgb_summary.json')['preprocessing'],
        'limitations':['Test images are selected pose-usable crops; this does not measure person-detection recall.',
            'Adjacent crops are correlated; source-label averages supplement image metrics.',
            'Some rare classes have no independent held-out-person test; zero support is unavailable, not zero accuracy.',
            'Background comes from one outdoor scene and cannot represent arbitrary empty fire scenes.',
            'Static classes cannot establish running or a fall event.',
            'Scores are uncalibrated; no live ESP32 or fire scene validation.']}
    save(RUN/'metrics.json',report);save(RUN/'training_manifest.json',train)
    for split in ['validation','test','local_diagnostic']:
        print(split,{k:report[split][k] for k in ['samples','accuracy','macro_f1_supported_classes']},flush=True)
    print('FINISHED',RUN/'weights/best.pt',flush=True)


if __name__=='__main__':main()
