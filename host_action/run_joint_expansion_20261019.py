"""Fine-tune temporal/final video layers, retaining frozen held-out segments."""
import argparse
from collections import defaultdict
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
from zoneinfo import ZoneInfo

from run_balanced_expansion_20261019 import balanced_weights, digest, target_shortfalls, validation_key
from download_public_expansion_20261018 import BASE, read, save

RUN = BASE / 'data/runs/joint_expansion_20261019'
PREPARED = BASE / 'data/prepared/overnight_expansion_20261018'
PRIOR = BASE / 'data/runs/balanced_expansion_20261019'
TRIALS = [{'name':'motion_new10_kd25','epochs':25,'seed':42,'tsm_last':False},
          {'name':'video_last_new10_kd25','epochs':25,'seed':73,'tsm_last':True}]
ARCHITECTURE = 'joint_rgb_tsm_feature_head'


def status(stage, **fields):
    save(RUN/'status.json',{'stage':stage,'pid':os.getpid(),
         'updated':datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),**fields})


def checkpoint_save(path, value):
    import torch
    temporary=path.with_suffix(path.suffix+'.tmp');torch.save(value,temporary);temporary.replace(path)


def configure(model, trial):
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith(('head.','encoders.gru.project.','encoders.gru.temporal.')) or
                         (trial['tsm_last'] and name.startswith('encoders.tsm.backbone.layer4.')))
    # Frozen BN statistics and parameters remain consistent across datasets.
    from torch import nn
    for module in model.modules():
        if isinstance(module,nn.BatchNorm2d):
            for p in module.parameters():p.requires_grad_(False)


def load_joint_model(path, device='cpu'):
    import torch
    import rgb_video_pipeline as rgb
    from public_refinement import RefinedVideoNet
    cp=torch.load(path,map_location='cpu',weights_only=True)
    if cp['architecture']!=ARCHITECTURE or cp['labels']!=rgb.LABELS or cp['steps']!=rgb.STEPS or cp['sample_hz']!=rgb.HZ or cp['size']!=rgb.SIZE:
        raise ValueError('Joint checkpoint/preprocessing mismatch')
    model=RefinedVideoNet(cp['encoders'],cp['head_kind'])
    model.load_state_dict(cp['state_dict'],strict=True)
    return model.to(device).eval(),cp


def train(smoke=False):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
    import rgb_video_pipeline as rgb
    from public_refinement import RefinedVideoNet,build_head
    torch.set_num_threads(3);cv2.setNumThreads(1)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    previous=read(PRIOR/'summary.json');policy=read(BASE/'data/runs/acceptance_20261017.json')
    old_segments=read(BASE/'data/prepared/rgb_video_20261017/segments.json')
    segments=read(PREPARED/'segments.json')
    if segments[:len(old_segments)]!=old_segments or any(s['split']!='train' for s in segments[len(old_segments):]):
        raise ValueError('Original labels, groups, windows or held-out denominator changed')
    rows=[{**w,'id':s['id'],'allowed_labels':s['allowed_labels'],'dataset':s['dataset'],
           'group':s['group'],'split':s['split']} for s in segments for w in s['windows']]
    splits={split:[s for s in segments if s['split']==split] for split in ['train','val','test']}
    train_indices=[i for i,r in enumerate(rows) if r['split']=='train']
    training_rows=[rows[i] for i in train_indices]
    old_ids={s['id'] for s in old_segments}
    baseline=torch.load(previous['weights'],map_location='cpu',weights_only=True)
    if baseline['architecture']!='rgb_tsm_feature_head':raise ValueError('Expected original fusion baseline')
    feature_plan=read(PRIOR/'plan.json')
    feature_path=PRIOR/'features.npy'
    if feature_plan['inventory']['segments_sha256']!=digest(PREPARED/'segments.json') or feature_plan['inventory']['encoders']!=baseline['encoders']:
        raise ValueError('Teacher feature inventory mismatch')
    inventory={'segments_sha256':digest(PREPARED/'segments.json'),
        'baseline_sha256':digest(Path(previous['weights'])),'features_sha256':digest(feature_path),
        'code_sha256':{n:digest(BASE/n) for n in ['run_joint_expansion_20261019.py','public_refinement.py','rgb_video_pipeline.py','tsm_video.py']}}
    plan={'trials':TRIALS,'inventory':inventory,'acceptance':policy,
        'selection':'Original supported-validation constraint key; prior model is a candidate; final chosen model tested once',
        'new_source_sampling_mass':.1,'balance_power':.5,'distillation_weight':.25,'temperature':2.,
        'batch_size':2,'accumulate_batches':4,'samples_per_epoch':4096,'early_stop_patience':5,
        'warm_start':previous['weights'],'heldout_unchanged':True,
        'limitations':previous['limitations']+['Teacher distillation is training-only regularization, not new ground truth.']}
    if not smoke:
        if (RUN/'plan.json').exists() and read(RUN/'plan.json')!=plan:raise RuntimeError('Joint plan changed; use a new directory')
        save(RUN/'plan.json',plan)
    features=np.load(feature_path,mmap_mode='r')
    if len(features)!=len(rows):raise ValueError('Teacher rows changed')
    teacher_head=build_head(baseline['head_kind']).cuda().eval();teacher_head.load_state_dict(baseline['head_state_dict'])
    teacher=np.empty((len(rows),len(rgb.LABELS)),np.float32)
    with torch.inference_mode():
        for i in range(0,len(rows),256):
            x=torch.from_numpy(np.array(features[i:i+256],dtype=np.float32)).cuda()
            teacher[i:i+len(x)]=(teacher_head(x)/2).softmax(1).cpu().numpy()
    del teacher_head

    class Training(Dataset):
        def __init__(self):self.rgb=rgb.WindowDataset(training_rows,training=True)
        def __len__(self):return len(training_rows)
        def __getitem__(self,i):
            x,mask=self.rgb[i]
            return x,mask,torch.from_numpy(teacher[train_indices[i]])

    def evaluate(model,split):
        indices=[i for i,r in enumerate(rows) if r['split']==split]
        subset=[rows[i] for i in indices];pred=defaultdict(list);position=0
        loader=DataLoader(rgb.WindowDataset(subset),batch_size=2,shuffle=False,num_workers=0)
        model.eval()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            for x,_ in loader:
                values=model(x.cuda()).float().softmax(1).cpu().numpy()
                if not np.isfinite(values).all():raise ValueError('Nonfinite predictions')
                for row,value in zip(subset[position:position+len(values)],values):pred[row['id']].append(value)
                position+=len(values)
        return rgb.metrics(splits[split],pred)

    candidates=[]
    weights=balanced_weights(training_rows,old_ids,.1,.5)
    for trial in TRIALS[:1] if smoke else TRIALS:
        folder=RUN/trial['name'];folder.mkdir(parents=True,exist_ok=True)
        if not smoke and (folder/'validation.json').exists():
            report=read(folder/'validation.json')
            candidates.append({'name':trial['name'],'family':'joint_fusion','weights':str(folder/'best.pt'),
                               'selection_key':validation_key(report,policy),'score':rgb.selection_score(report)})
            continue
        model=RefinedVideoNet(baseline['encoders'],baseline['head_kind']).cuda()
        model.head.load_state_dict(baseline['head_state_dict']);configure(model,trial)
        torch.manual_seed(trial['seed']);random.seed(trial['seed']);np.random.seed(trial['seed'])
        if smoke:
            x,_=next(iter(DataLoader(rgb.WindowDataset(training_rows[:2]),batch_size=2)))
            model.eval()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                direct=(model(x.cuda()).float()/2).softmax(1).cpu().numpy()
            np.testing.assert_allclose(direct,teacher[train_indices[:2]],rtol=.03,atol=.01)
            model.train();model.encoders.gru.temporal.train(True)
            loss=model(x.cuda()).float().square().mean();loss.backward()
            assert any(p.grad is not None for n,p in model.named_parameters() if n.startswith('encoders.gru.temporal.'))
            assert all(p.grad is None for n,p in model.named_parameters() if not p.requires_grad)
            configure(model,TRIALS[1])
            assert any(p.requires_grad for n,p in model.named_parameters() if n.startswith('encoders.tsm.backbone.layer4.'))
            assert all(not p.requires_grad for module in model.modules() if isinstance(module,torch.nn.BatchNorm2d) for p in module.parameters())
            print('PASS teacher/direct consistency and temporal-layer gradients; held-outs unchanged',flush=True)
            return
        groups=[]
        for prefix,lr in [('head.',2e-5),('encoders.gru.',1e-5),('encoders.tsm.',2e-6)]:
            parameters=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith(prefix)]
            if parameters:groups.append({'params':parameters,'lr':lr})
        optimizer=torch.optim.AdamW(groups,weight_decay=.01)
        scaler=torch.amp.GradScaler('cuda');history=[];best_key=(-1,-1.,-1.);best_epoch=0;first_epoch=1
        resume_path=folder/'resume.pt'
        if resume_path.exists():
            resume=torch.load(resume_path,map_location='cpu',weights_only=True)
            model.load_state_dict(resume['state_dict']);optimizer.load_state_dict(resume['optimizer'])
            scaler.load_state_dict(resume['scaler']);history=resume['history'];best_key=tuple(resume['best_key'])
            best_epoch=resume['best_epoch'];first_epoch=resume['epoch']+1;del resume
        for epoch in range(first_epoch,trial['epochs']+1):
            if history and history[-1]['epoch']-best_epoch>=5:break
            seed=trial['seed']+epoch;torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
            sampler=WeightedRandomSampler(weights,4096,replacement=True,generator=torch.Generator().manual_seed(seed))
            loader=DataLoader(Training(),batch_size=2,sampler=sampler,num_workers=0)
            model.train();model.encoders.gru.temporal.train(True)
            optimizer.zero_grad(set_to_none=True);losses=[]
            status('training_joint',trial=trial['name'],epoch=epoch,batch=0,batches=len(loader))
            for batch,(x,mask,target) in enumerate(loader,1):
                with torch.autocast('cuda',dtype=torch.float16):
                    logits=model(x.cuda()).float();mask=mask.cuda()
                    partial=(torch.logsumexp(logits,1)-torch.logsumexp(logits.masked_fill(~mask,-torch.inf),1)).mean()
                    distill=F.kl_div(F.log_softmax(logits/2,1),target.cuda(),reduction='batchmean')*4
                    loss=partial+.25*distill
                if not torch.isfinite(loss):raise ValueError('Nonfinite joint loss')
                scaler.scale(loss/4).backward()
                if batch%4==0 or batch==len(loader):
                    scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()))
                if batch%32==0:
                    status('training_joint',trial=trial['name'],epoch=epoch,batch=batch,batches=len(loader),loss=float(np.mean(losses[-32:])))
                    print('JOINT BATCH',trial['name'],'epoch',epoch,batch,'/',len(loader),'loss',round(float(np.mean(losses[-32:])),4),flush=True)
            status('validating_joint',trial=trial['name'],epoch=epoch)
            report=evaluate(model,'val');key=validation_key(report,policy)
            record={'epoch':epoch,'loss':float(np.mean(losses)),'validation_selection_key':key,
                    'validation_score':rgb.selection_score(report),'validation_target_accuracy':report['target_accuracy_including_unknown']}
            history.append(record);print(trial['name'],json.dumps(record),flush=True)
            if key>best_key:
                best_key=key;best_epoch=epoch
                checkpoint_save(folder/'best.pt',{'architecture':ARCHITECTURE,'head_kind':baseline['head_kind'],
                    'encoders':baseline['encoders'],'state_dict':{n:p.detach().cpu() for n,p in model.state_dict().items()},
                    'labels':rgb.LABELS,'steps':rgb.STEPS,'sample_hz':rgb.HZ,'size':rgb.SIZE,'best_epoch':epoch,'inventory':inventory})
                save(folder/'best_validation.json',report)
            save(folder/'history.json',history)
            checkpoint_save(resume_path,{'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),
                'scaler':scaler.state_dict(),'history':history,'best_key':best_key,'best_epoch':best_epoch,'epoch':epoch})
        report=read(folder/'best_validation.json');save(folder/'validation.json',report)
        candidates.append({'name':trial['name'],'family':'joint_fusion','weights':str(folder/'best.pt'),
                           'selection_key':validation_key(report,policy),'score':rgb.selection_score(report)})
        del model,optimizer,scaler;torch.cuda.empty_cache()
    prior_val=read(Path(previous['weights']).parent/'validation.json')
    if {r['id'] for r in prior_val['segment_predictions']}!={s['id'] for s in splits['val']}:
        raise ValueError('Previous validation denominator mismatch')
    candidates.append({**previous['selected'],'family':'previous_best','selection_key':validation_key(prior_val,policy)})
    selected=max(candidates,key=lambda x:tuple(x['selection_key']));save(RUN/'selection.json',{'selected':selected,'candidates':candidates})
    status('testing_joint')
    if selected['family']=='joint_fusion':
        model,_=load_joint_model(selected['weights'],'cuda');test=evaluate(model,'test')
    else:test=read(PRIOR/'test_metrics.json')
    shortfalls=target_shortfalls(test,policy);save(RUN/'test_metrics.json',test)
    save(RUN/'summary.json',{'selected':selected,'weights':selected['weights'],'candidates':candidates,
        'acceptance':policy,'test_target_accuracy_including_unknown':test['target_accuracy_including_unknown'],
        'target_recalls':{label:test['per_class'][label] for label in policy['targets']},
        'public_thresholds_passed':not shortfalls,'deployment_acceptance_passed':False,
        'remaining_shortfalls':shortfalls,'limitations':plan['limitations']})
    status('public_thresholds_met' if not shortfalls else 'search_finished_targets_unmet')
    save(RUN/'completion.json',{'finished':datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                              'target_met':not shortfalls,'summary':str(RUN/'summary.json')})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'worker.lock').open('a') as singleton:
        fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.smoke and (RUN/'summary.json').exists():print('Completed joint experiment retained');return
        try:
            if not args.smoke:status('waiting_for_gpu')
            with (BASE/'data/runs/gpu_training.lock').open('a') as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX);train(args.smoke)
        except Exception as error:
            if not args.smoke:
                save(RUN/'failure.json',{'message':str(error),'type':type(error).__name__,'pid':os.getpid()});status('failed',error=str(error))
            raise


if __name__=='__main__':main()
