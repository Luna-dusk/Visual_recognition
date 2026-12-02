"""Train a grouped YOLO-pose action model with explicit partial-label supervision."""
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from action_baseline import ActionNet, augment_windows, body_only, windows_for_segment
from prepare_merged_actions import ACTIONS, BASE, OUT, read, save

RUN = BASE/'data/runs/merged_temporal_20261017'
STEPS = 10


def partial_loss(logits, allowed):
    """Coarse lying/non-fall labels constrain a set, not an invented fine class."""
    if not allowed.any(dim=1).all():raise ValueError('Empty target label set')
    return (torch.logsumexp(logits,dim=1)-torch.logsumexp(logits.masked_fill(~allowed,-torch.inf),dim=1)).mean()


def build_rows():
    records=read(OUT/'prepared.json');rows=defaultdict(list);segments=defaultdict(list)
    group_splits=defaultdict(set)
    for record in records:
        group_splits[record['group']].add(record['split'])
        with np.load(OUT/'features'/(record['id']+'.npz')) as data:
            times,features=data['time_s'],data['features']
        if record['kind']=='cached':
            definitions=[{'start_s':float(times[0]),'end_s':float(times[-1]),'allowed_labels':None}]
        else:definitions=record['segments']
        for si,seg in enumerate(definitions):
            labels=seg['allowed_labels']
            if labels==['background']:continue
            sid=f"{record['id']}:{si}"
            group={'id':sid,'clip':record['id'],'dataset':record['dataset'],'source':record['source'],
                   'identity_group':record['group'],'allowed_labels':labels,'start_s':seg['start_s'],'end_s':seg['end_s']}
            segments[record['split']].append(group)
            if not len(times):continue
            if record['kind']=='image':
                windows=[(0.,np.repeat(features,STEPS,axis=0))] if features[0,55]==1 else []
            else:
                start=max(seg['start_s'],float(times[0]));end=min(seg['end_s'],float(times[-1]))
                windows=windows_for_segment(times,features,start,end,stride=.3,window_steps=STEPS)
                # A short clip may supply >=70% of a 1-second window. Unknown
                # leading context is zero-masked, never fabricated as a pose.
                if not windows and .6<=end-start<.9:
                    targets=np.arange(start,end+1e-6,.1);indices=np.abs(times[:,None]-targets).argmin(axis=0)
                    selected=features[indices];window=np.zeros((STEPS,56),np.float32)
                    window[-min(STEPS,len(selected)):]=selected[-STEPS:]
                    if window[:,55].mean()>=.7:windows=[(start,window)]
            for beginning,window in windows:
                allowed=labels
                if record['kind']=='cached':
                    positions=np.flatnonzero((times>=beginning-1e-6)&(times<=beginning+.9+1e-6))
                    sets=[set(record['frame_allowed_labels'][i]) for i in positions]
                    allowed=['fall_event'] if any(s=={'fall_event'} for s in sets) else sorted(set.intersection(*sets)) if sets else []
                if not allowed:continue
                rows[record['split']].append({'segment':sid,'clip':record['id'],'group':record['group'],
                    'dataset':record['dataset'],'source':record['source'],'allowed_labels':allowed,
                    'start_s':beginning,'feature':body_only(window)})
    bad={g:sorted(s) for g,s in group_splits.items() if len(s)>1}
    if bad:raise ValueError(f'Identity/source group leakage: {bad}')
    return rows,segments


def matrix_metrics(truth,predicted):
    n=len(ACTIONS);matrix=np.zeros((n,n),int)
    for y,p in zip(truth,predicted):matrix[y,p]+=1
    supports=matrix.sum(1);preds=matrix.sum(0);diagonal=matrix.diagonal()
    precision=np.divide(diagonal,preds,out=np.zeros(n,float),where=preds>0)
    recall=np.divide(diagonal,supports,out=np.zeros(n,float),where=supports>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(n,float),where=precision+recall>0)
    return {'samples':int(supports.sum()),'accuracy':float(diagonal.sum()/supports.sum()) if supports.sum() else None,
        'macro_f1_supported_classes':float(f1[supports>0].mean()) if (supports>0).any() else None,
        'confusion_matrix':matrix.tolist(),
        'per_class':{label:{'support':int(supports[i]),'precision':float(precision[i]) if supports[i] else None,
                          'recall':float(recall[i]) if supports[i] else None,'f1':float(f1[i]) if supports[i] else None}
                     for i,label in enumerate(ACTIONS)}}


def evaluate(model,rows,segments,details=False):
    model.eval();probabilities=[]
    with torch.no_grad():
        for i in range(0,len(rows),512):
            batch=torch.from_numpy(np.stack([r['feature'] for r in rows[i:i+512]])).cuda()
            probabilities.extend(model(batch).softmax(1).cpu().numpy())
    predictions=np.argmax(probabilities,axis=1) if probabilities else np.array([],int)
    fine=[i for i,r in enumerate(rows) if len(r['allowed_labels'])==1]
    result=matrix_metrics([ACTIONS.index(rows[i]['allowed_labels'][0]) for i in fine],[int(predictions[i]) for i in fine])
    by_segment=defaultdict(list);by_clip=defaultdict(list)
    for row,prob in zip(rows,probabilities):
        by_segment[row['segment']].append(prob);by_clip[row['clip']].append(prob)
    group_results=[]
    for group in segments:
        values=by_segment[group['id']];average=np.mean(values,axis=0) if values else None
        predicted=ACTIONS[int(average.argmax())] if average is not None else None
        group_results.append({**group,'usable_windows':len(values),'prediction':predicted,
             'score':float(average.max()) if average is not None else None,
             'correct':predicted in group['allowed_labels'] if group['allowed_labels'] is not None else None})
    fine_groups=[g for g in group_results if g['allowed_labels'] is not None and len(g['allowed_labels'])==1]
    result['fine_segment_total']=len(fine_groups)
    result['fine_segment_coverage']=sum(g['usable_windows']>0 for g in fine_groups)/len(fine_groups) if fine_groups else None
    result['fine_segment_accuracy_including_unknown']=sum(bool(g['correct']) for g in fine_groups)/len(fine_groups) if fine_groups else None
    result['fine_segment_accuracy_covered']=sum(bool(g['correct']) for g in fine_groups)/sum(g['usable_windows']>0 for g in fine_groups) if any(g['usable_windows'] for g in fine_groups) else None
    result['by_dataset']={}
    for dataset in sorted({g['dataset'] for g in fine_groups}):
        chosen=[g for g in fine_groups if g['dataset']==dataset]
        result['by_dataset'][dataset]={'fine_segments':len(chosen),'covered_segments':sum(g['usable_windows']>0 for g in chosen),
            'accuracy_including_unknown':sum(bool(g['correct']) for g in chosen)/len(chosen),
            'per_class':{label:{'segments':sum(g['allowed_labels']==[label] for g in chosen),
                               'correct':sum(bool(g['correct']) for g in chosen if g['allowed_labels']==[label])}
                         for label in ACTIONS if any(g['allowed_labels']==[label] for g in chosen)}}
    result['all_window_count']=len(rows)
    result['partial_label_window_count']=len(rows)-len(fine)
    if details:
        result['segment_predictions']=group_results
        result['window_predictions']=[{**{k:v for k,v in r.items() if k!='feature'},'prediction':ACTIONS[int(p)],
             'uncalibrated_score':float(np.max(prob)),'fall_score':float(prob[ACTIONS.index('fall_event')])}
            for r,p,prob in zip(rows,predictions,probabilities)]
    return result


def main():
    if RUN.exists():raise FileExistsError('Existing experiment retained; choose a new run')
    RUN.mkdir(parents=True);torch.set_num_threads(4);torch.manual_seed(42);rng=np.random.default_rng(42)
    rows,segments=build_rows();training=rows['train']
    if not training or not rows['val']:raise ValueError('Missing train/validation data')
    masks=np.zeros((len(training),len(ACTIONS)),bool)
    for i,row in enumerate(training):masks[i,[ACTIONS.index(v) for v in row['allowed_labels']]]=True
    x=np.stack([r['feature'] for r in training]);keys=[(r['dataset'],r['group'],tuple(r['allowed_labels'])) for r in training]
    counts=Counter(keys);group_counts=Counter((d,l) for d,g,l in set(keys));dataset_counts=Counter(l for d,l in set(group_counts))
    weights=[(0.3 if len(labels)>1 else 1.)/(counts[(d,g,labels)]*group_counts[(d,labels)]*dataset_counts[labels]) for d,g,labels in keys]
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(masks)),batch_size=128,
        sampler=WeightedRandomSampler(weights,max(2048,len(training)),replacement=True),num_workers=0)
    model=ActionNet(len(ACTIONS)).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    best,best_score,best_epoch=None,-1.,0;history=[]
    for epoch in range(1,101):
        model.train();losses=[]
        for features,allowed in loader:
            optimizer.zero_grad(set_to_none=True)
            features=body_only(augment_windows(features.numpy(),rng))
            loss=partial_loss(model(torch.from_numpy(features).cuda()),allowed.cuda())
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step();losses.append(float(loss.detach()))
        validation=evaluate(model,rows['val'],segments['val'])
        score=validation['macro_f1_supported_classes']
        history.append({'epoch':epoch,'training_loss':float(np.mean(losses)),'val_window_macro_f1':score,
                        'val_segment_accuracy_all':validation['fine_segment_accuracy_including_unknown']})
        if score>best_score:best_score,best_epoch,best=score,epoch,copy.deepcopy(model.state_dict())
        if epoch==1 or epoch%5==0:print(json.dumps(history[-1]),flush=True)
        if epoch-best_epoch>=15:break
    model.load_state_dict(best);model.eval()
    torch.save({'task':'merged_temporal_actions','state_dict':{k:v.cpu() for k,v in best.items()},
        'labels':ACTIONS,'sample_hz':10,'window':STEPS,'features':56,'feature_mode':'body_only',
        'pose_model':'yolo26n-pose.pt','pose_rect':False,'best_epoch':best_epoch,
        'warning':'Experimental source-grouped action classifier; partial lying labels marginalized; scores uncalibrated.'},RUN/'action_baseline.pt')
    report={'labels':ACTIONS,'best_epoch':best_epoch,'history':history,
        'training_window_count':len(training),'training_by_dataset':dict(Counter(r['dataset'] for r in training)),
        'training_singleton_labels':dict(Counter(r['allowed_labels'][0] for r in training if len(r['allowed_labels'])==1)),
        'validation':evaluate(model,rows['val'],segments['val'],True),
        'test':evaluate(model,rows['test'],segments['test'],True),
        'local_diagnostic':evaluate(model,rows['diagnostic'],segments['diagnostic'],True),
        'limitations':['Static photos repeated as posture inputs do not prove duration.',
            'XRF55 late intervals and HMDB51 are weak clip-level labels, not precise onset labels.',
            'Published GMD falling intervals may include lying aftermath.',
            'Unknown original actors/sessions in HMDB51, URFall and DarkAct limit subject-independence claims.',
            'Evaluation includes source-specific held-out data, not live ESP32 or fire scenes.',
            'Rare prone/curled classes lack independent held-out-person test coverage; local diagnostic was previously inspected.',
            'Missing or ambiguous poses stay unknown and count as incorrect in total fine-segment accuracy.']}
    save(RUN/'metrics.json',report)
    save(RUN/'training_manifest.json',[{k:v for k,v in r.items() if k!='feature'} for r in training])
    window_counts={s:Counter(r['segment'] for r in values) for s,values in rows.items()}
    save(RUN/'data_usage.json',{s:[{**g,'usable_windows':window_counts[s][g['id']]} for g in values] for s,values in segments.items()})
    for name in ['validation','test','local_diagnostic']:
        print(name,json.dumps({k:v for k,v in report[name].items() if k not in ['window_predictions','segment_predictions','confusion_matrix','per_class']},ensure_ascii=False),flush=True)
    print('FINISHED',RUN/'action_baseline.pt',flush=True)


if __name__=='__main__':main()
