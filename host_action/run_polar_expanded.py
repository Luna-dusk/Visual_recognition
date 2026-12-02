"""Two prespecified detector trials; validation chooses, fixed test evaluates once."""
import fcntl
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

import train_polar_detector as evaluation
from prepare_merged_actions import BASE, read, save

DATA = BASE / 'data/prepared/polar_full_20261017'
RUN = BASE / 'data/runs/polar_full_20261017'
OLD = BASE / 'data/prepared/polar_boxes_20261017'
TRIALS = [
    {'name': 'small_640', 'weights': 'weights/yolo26s.pt', 'epochs': 65, 'batch': 8, 'lr0': .001},
    {'name': 'nano_warm_640', 'weights': 'data/runs/polar_detector_20261017/weights/best.pt',
     'epochs': 40, 'batch': 12, 'lr0': .0004},
]


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    rows = read(OLD / 'all_audited.json')
    groups = defaultdict(set)
    hashes = defaultdict(set)
    for row in rows:
        groups[row['group']].add(row['split'])
        hashes[row['pixel_sha256']].add(row['split'])
    if any(len(v) > 1 for v in groups.values()) or any(len(v) > 1 for v in hashes.values()):
        raise ValueError('Cross-split duplicate or source component')
    previous = read(OLD / 'manifest.json')
    for split in ['val', 'test']:
        before = {r['pixel_sha256'] for r in previous if r['split'] == split}
        after = {r['pixel_sha256'] for r in rows if r['split'] == split}
        if before != after:
            raise ValueError('Existing held-out split changed')
    prepared = []
    for row in rows:
        image = DATA / 'images' / row['split'] / Path(row['source']).name
        label = DATA / 'labels' / row['split'] / (image.stem + '.txt')
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        if not image.exists():
            os.link(row['source'], image)
        label.write_text(''.join(str(int(b[0])) + ' ' + ' '.join(f'{v:.8f}' for v in b[1:]) + '\n'
                                 for b in row['boxes']))
        prepared.append({**row, 'prepared_file': str(image), 'label_file': str(label)})
    frozen_val = {Path(p).name for p in (OLD / 'val_train.txt').read_text().splitlines()}
    (DATA / 'val_train.txt').write_text(''.join(r['prepared_file'] + '\n' for r in prepared
                                               if r['split'] == 'val' and Path(r['source']).name in frozen_val))
    names = yaml.safe_load((OLD / 'dataset.yaml').read_text())['names']
    (DATA / 'dataset.yaml').write_text(yaml.safe_dump({
        'path': str(DATA), 'train': 'images/train', 'val': 'val_train.txt',
        'test': 'images/test', 'names': names}, sort_keys=False))
    save(DATA / 'manifest.json', prepared)
    save(DATA / 'audit.json', {
        'counts': dict(Counter(r['split'] for r in prepared)),
        'train_image_presence_by_class': dict(Counter(names[int(b[0])] for r in prepared
                                                     if r['split'] == 'train' for b in r['boxes'])),
        'held_out_images_unchanged': True, 'source_component_leakage': False,
        'original_audit': str(OLD / 'audit.json'),
        'test_fingerprint': hashlib.sha256('\n'.join(sorted(r['pixel_sha256'] for r in prepared
                                                           if r['split'] == 'test')).encode()).hexdigest(),
        'limitations': read(OLD / 'audit.json')['limitations']})
    print('DATA READY', read(DATA / 'audit.json')['counts'], flush=True)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'summary.json').exists():
        print('Already completed; retained', RUN, flush=True)
        return
    prepare()
    save(RUN / 'plan.json', {'trials': TRIALS, 'test_selection': 'none; validation only',
         'selection_metric': 'full validation accuracy including missed detections',
         'acceptance': read(BASE / 'data/runs/acceptance_20261017.json')})
    with (BASE / 'data/runs/gpu_training.lock').open('w') as lock:
        print('WAITING GPU LOCK', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; do not silently fall back to CPU')
        torch.set_num_threads(3)
        candidates = []
        for trial in TRIALS:
            folder = RUN / trial['name']
            evaluation.DATA, evaluation.RUN = DATA, folder
            if not (folder / 'training_complete.json').exists():
                if (folder / 'weights/last.pt').exists():
                    model = YOLO(str(folder / 'weights/last.pt'))
                    model.train(resume=True, device=0)
                else:
                    model = YOLO(str(BASE / trial['weights']))
                    model.train(data=str(DATA / 'dataset.yaml'), project=str(RUN), name=trial['name'],
                        exist_ok=folder.exists(), device=0, epochs=trial['epochs'], patience=12,
                        imgsz=640, batch=trial['batch'], workers=1, cache=False,
                        seed=42, deterministic=True, optimizer='AdamW', lr0=trial['lr0'],
                        weight_decay=.0005, amp=True, plots=True, verbose=False,
                        close_mosaic=8, mosaic=.5, mixup=0., degrees=5, translate=.1,
                        scale=.3, fliplr=.5, flipud=0.)
                save(folder / 'training_complete.json', {'weights': str(folder / 'weights/best.pt')})
                del model
                torch.cuda.empty_cache()
            model = YOLO(str(folder / 'weights/best.pt'))
            metric_file = folder / 'val_person_accuracy.json'
            validation = read(metric_file) if metric_file.exists() else evaluation.person_accuracy(model, 'val', imgsz=640)
            candidates.append({'name': trial['name'], 'validation_accuracy': validation['accuracy_including_missed_detections']})
            del model
            torch.cuda.empty_cache()
        chosen = max(candidates, key=lambda v: v['validation_accuracy'])
        selected = RUN / 'selected_evaluation'
        selected.mkdir(exist_ok=True)
        evaluation.RUN = selected
        best_path = RUN / chosen['name'] / 'weights/best.pt'
        model = YOLO(str(best_path))
        test = evaluation.person_accuracy(model, 'test', imgsz=640)
        native = model.val(data=str(DATA / 'dataset.yaml'), split='test', device=0, imgsz=640,
                           batch=8, workers=1, plots=True, project=str(selected), name='detection')
        save(selected / 'test_detection_metrics.json', native.results_dict)
        save(RUN / 'summary.json', {'candidates': candidates, 'selected': chosen,
            'weights': str(best_path), 'test_accuracy_including_misses': test['accuracy_including_missed_detections'],
            'per_class': test['per_class'], 'seven_action_acceptance_passed': False,
            'reason': 'Static nine-posture benchmark; fall event and fine prone/curled classes absent.'})
        print('FINISHED', json.dumps(read(RUN / 'summary.json')), flush=True)


if __name__ == '__main__':
    main()
