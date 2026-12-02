"""Native 32x24 temperature -> person / no person, with blocked time splits.

The public sensor is MLX90640, not the project's MLX90642. No claim of fire-scene
or cross-room acceptance is made. Dataset pickle globals are never executed.
"""
import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
ROOT = BASE / 'data/external/mlx90640/extracted'
RUN = BASE / 'data/runs/thermal_presence_20261019'


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(stage, **fields):
    save(RUN / 'status.json', {'stage': stage, 'pid': os.getpid(),
         'updated': datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), **fields})


class PlainDataOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError('Pickle globals forbidden: ' + module + '.' + name)


def build_network():
    from torch import nn
    return nn.Sequential(nn.Conv2d(2, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((3, 4)),
        nn.Flatten(), nn.Linear(24*3*4, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 1))


def preprocess(frames, median, mean, std):
    import numpy as np
    values = np.asarray(frames, dtype=np.float32).reshape(-1, 24, 32).copy()
    invalid = ~np.isfinite(values) | (values < -40) | (values > 300)
    values = np.where(invalid, np.asarray(median).reshape(1,24,32), values)
    relative = values - np.median(values, axis=(1,2), keepdims=True)
    return np.stack([np.clip((values-mean)/std, -10, 10), np.clip(relative/std, -10, 10)], 1).astype(np.float32)


def prepare():
    import numpy as np
    frames, rows, annotations, ignored = [], [], {}, []
    for path in sorted(ROOT.glob('*/*.joblib')):
        if path.stat().st_size > 64*1024**2:
            raise ValueError('Unexpectedly large data dump')
        folder = path.parent.name
        labelpath = path.with_suffix('.json')
        annotations[str(path)] = sha(path)
        annotations[str(labelpath)] = sha(labelpath)
        records = PlainDataOnly(io.BytesIO(path.read_bytes())).load()
        labels = read(labelpath)[folder]
        keyed = {}
        for key, label in labels.items():
            number, milliseconds = key.removeprefix(folder + '_').split('_')
            if int(number) in keyed:
                raise ValueError('Ambiguous frame number: ' + key)
            if len(label) != 3 or len(label[0]) != 4 or len(label[1]) != 4:
                raise ValueError('Malformed binary occupancy annotation')
            if any(v not in (0, 1) for half in label[:2] for v in half):
                raise ValueError('Invalid label bit')
            keyed[int(number)] = (key, int(milliseconds), int(bool(label[0][0] or label[1][0])))
        ordered = sorted(records, key=lambda r: r['timestamp'])
        lo, hi = float(ordered[0]['timestamp']), float(ordered[-1]['timestamp'])
        first, second = lo+.6*(hi-lo), lo+.8*(hi-lo)
        for rec in ordered:
            number, t = int(rec['frame_number']), float(rec['timestamp'])
            annotation = keyed.get(number)
            if annotation is None or abs(t*1000-annotation[1]) > 2:
                raise ValueError('Unmatched frame/label timestamp: ' + folder + '/' + str(number))
            if not isinstance(rec['pixels'], list) or len(rec['pixels']) != 768:
                raise ValueError('Expected 768 native temperatures')
            # Keep each recording's time blocks together, with a 10s guard on
            # both sides of each boundary. Never randomly split adjacent frames.
            if min(abs(t-first), abs(t-second)) <= 10:
                ignored.append({'key': annotation[0], 'reason': 'temporal_boundary_embargo_10s'})
                continue
            split = 'train' if t < first else 'val' if t < second else 'test'
            value = np.asarray(rec['pixels'], dtype=np.float32).reshape(24, 32)
            framehash = hashlib.sha256(np.nan_to_num(value, nan=-9999).tobytes()).hexdigest()
            frames.append(value)
            rows.append({'key': annotation[0], 'folder': folder, 'timestamp': t,
                         'split': split, 'label': annotation[2], 'raw_sha256': framehash})
    if not frames:
        raise ValueError('No annotated native thermal frames')
    # Exact duplicates have held-out priority and cannot cross time blocks.
    rank = {'test': 0, 'val': 1, 'train': 2}
    chosen = {}
    for i in sorted(range(len(rows)), key=lambda i: rank[rows[i]['split']]):
        digest = rows[i]['raw_sha256']
        if digest in chosen:
            ignored.append({'key': rows[i]['key'], 'reason': 'exact_raw_duplicate'})
        else:
            chosen[digest] = i
    ids = sorted(chosen.values())
    x = np.stack([frames[i] for i in ids]); rows = [rows[i] for i in ids]
    train_ids = [i for i,r in enumerate(rows) if r['split']=='train']
    train = x[train_ids].copy()
    train[(~np.isfinite(train)) | (train < -40) | (train > 300)] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(train, axis=0)
    median[~np.isfinite(median)] = np.nanmedian(train)
    repaired = np.where(np.isfinite(train), train, median)
    mean, std = float(repaired.mean()), max(.1, float(repaired.std()))
    normalization = {'pixel_medians': median.tolist(), 'mean': mean, 'std': std,
                     'fit_split': 'train', 'invalid_range_c': [-40, 300],
                     'features': ['absolute_train_standardized', 'frame_median_relative']}
    for split in ['train','val','test']:
        if {r['label'] for r in rows if r['split']==split} != {0,1}:
            raise ValueError('Both presence classes required in each split')
    plan = {'source_sha256': annotations, 'code_sha256': sha(Path(__file__)),
        'split': 'Each recording: chronological 60/20/20; +/-10s boundary embargo; exact duplicates removed',
        'classes': ['no_person','person'], 'epochs': 60, 'patience': 8, 'seed': 42,
        'threshold': .5, 'normalization': normalization,
        'selection': 'validation balanced accuracy, then person recall, then accuracy; test once',
        'limitations': ['Within-recording time-block evaluation; actors and room are not independent.',
            'One room and one sensor mounting; no fire, smoke, hot-empty scenes or ESP32 live acceptance.',
            'Public native MLX90640 data; deployment MLX90642 transfer remains unvalidated.',
            'Rendered DarkAct thermal videos are separate auxiliary data, not native temperature matrices.']}
    if (RUN/'plan.json').exists() and read(RUN/'plan.json') != plan:
        raise RuntimeError('Frozen thermal inputs or policy changed; choose a new run')
    save(RUN/'plan.json', plan)
    save(RUN/'source_manifest.json', rows)
    save(RUN/'audit.json', {'frames': len(rows), 'ignored': ignored,
        'counts': {s: {str(y):sum(r['split']==s and r['label']==y for r in rows) for y in [0,1]}
                   for s in ['train','val','test']}, 'no_pickle_globals_executed': True,
        'label_rule': 'left[0] OR right[0], independent of posture bits',
        'normalization_fitted_on_train_only': True})
    return preprocess(x, median, mean, std), rows, plan


def binary_metrics(labels, probs):
    import numpy as np
    labels, probs = np.asarray(labels), np.asarray(probs)
    predicted = (probs >= .5).astype(int)
    valid = np.isfinite(probs)
    confusion = [[int(np.sum((labels==a)&(predicted==b)&valid)) for b in [0,1]] for a in [0,1]]
    recalls = [confusion[y][y] / int(np.sum(labels==y)) for y in [0,1]]
    return {'accuracy_including_unknown': float(np.mean((predicted==labels)&valid)),
        'balanced_accuracy': float(np.mean(recalls)), 'no_person_recall': recalls[0], 'person_recall': recalls[1],
        'unknown': int(np.sum(~valid)), 'confusion_matrix': confusion,
        'class_order': ['no_person','person'], 'samples': len(labels)}


def run():
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    torch.set_num_threads(2)
    torch.manual_seed(42);np.random.seed(42)
    status('preparing_thermal_presence')
    x, rows, plan = prepare()
    labels = np.array([r['label'] for r in rows], dtype=np.float32)
    ids = {s: [i for i,r in enumerate(rows) if r['split']==s] for s in ['train','val','test']}
    model=build_network()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    trainloader=DataLoader(TensorDataset(torch.from_numpy(x[ids['train']]),torch.from_numpy(labels[ids['train']])),
                           batch_size=64,shuffle=True)
    def evaluate(split):
        model.eval()
        with torch.inference_mode():
            probability=model(torch.from_numpy(x[ids[split]])).flatten().sigmoid().numpy()
        return binary_metrics(labels[ids[split]], probability), probability
    best=(-1.,-1.,-1.);best_epoch=0;history=[];start=1
    resume=RUN/'resume.pt'
    if resume.exists():
        checkpoint=torch.load(resume,weights_only=True,map_location='cpu')
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
        history=checkpoint['history'];best=tuple(checkpoint['best']);best_epoch=checkpoint['best_epoch'];start=checkpoint['epoch']+1
    for epoch in range(start,61):
        if epoch-best_epoch>8:break
        torch.manual_seed(42+epoch)
        model.train();losses=[]
        status('training_thermal_presence',epoch=epoch,epochs=60)
        for value,y in trainloader:
            optimizer.zero_grad(set_to_none=True)
            # Small sensor noise and absolute offsets only on training examples.
            value=value.clone();value += torch.randn_like(value)*.03
            value[:,0] += (torch.rand(len(value),1,1)-.5)*2/plan['normalization']['std']
            loss=torch.nn.functional.binary_cross_entropy_with_logits(model(value).flatten(),y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite thermal training loss')
            loss.backward();optimizer.step();losses.append(float(loss.detach()))
        report,_=evaluate('val');key=(report['balanced_accuracy'],report['person_recall'],report['accuracy_including_unknown'])
        history.append({'epoch':epoch,'loss':float(np.mean(losses)),'validation':report})
        if key>best:
            best,best_epoch=key,epoch
            torch.save({'architecture':'native_thermal_presence_cnn_v1','state_dict':model.state_dict(),
                        'normalization':plan['normalization'],'classes':plan['classes'],'threshold':.5,
                        'best_epoch':epoch},RUN/'best.pt')
            save(RUN/'best_validation.json',report)
        save(RUN/'history.json',history)
        temporary=resume.with_suffix('.tmp')
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'history':history,
                    'best':best,'best_epoch':best_epoch,'epoch':epoch},temporary);temporary.replace(resume)
        print('THERMAL EPOCH',epoch,'loss',round(history[-1]['loss'],4),'val',report,flush=True)
    model.load_state_dict(torch.load(RUN/'best.pt',weights_only=True,map_location='cpu')['state_dict'])
    test,probability=evaluate('test')
    save(RUN/'test_metrics.json',test)
    save(RUN/'test_predictions.json',[{**rows[i],'probability_person':float(p)} for i,p in zip(ids['test'],probability)])
    summary={'task':'thermal_human_presence_binary','weights':str(RUN/'best.pt'),'test':test,
        'best_epoch':best_epoch,'validation':read(RUN/'best_validation.json'),
        'deployment_acceptance_passed':False,'limitations':plan['limitations']}
    save(RUN/'summary.json',summary)
    status('thermal_presence_finished',test=test)
    save(RUN/'completion.json',{'finished':datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()})
    print('THERMAL FINISHED',json.dumps(summary,ensure_ascii=False),flush=True)


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUN/'summary.json').exists():return
        try:run()
        except Exception as error:
            save(RUN/'failure.json',{'type':type(error).__name__,'message':str(error)})
            status('failed',error=str(error));raise


if __name__=='__main__':main()
