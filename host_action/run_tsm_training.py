"""Queue a reproducible TSM comparison after the existing RGB training finishes.

Only standard-library modules are loaded while waiting, conserving host RAM.
All candidates use the same frozen sources, windows, labels and split as GRU.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

BASE = Path(__file__).resolve().parent
RUN = BASE / 'data/runs/tsm_transfer_20261017'
BASELINE = BASE / 'data/runs/rgb_video_20261017'
TRIALS = [
    {'name': 'frozen_tsm', 'finetune': False, 'epochs': 30, 'lr': .0005},
    {'name': 'finetuned_tsm', 'finetune': True, 'epochs': 20, 'lr': .0002},
]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def wait_for_baseline():
    print('TSM QUEUED: waiting for the existing RGB worker; no GPU allocated', flush=True)
    while not (BASELINE / 'summary.json').exists():
        info = json.loads((BASE / 'data/runs/rgb_video_worker.json').read_text())
        process = Path('/proc') / str(info['pid'])
        try:
            command = (process / 'cmdline').read_bytes()
            status = (process / 'stat').read_text().split(') ', 1)[1].split()[0]
        except FileNotFoundError:
            raise RuntimeError('RGB worker exited without summary; inspect rgb_video_worker.log')
        if b'rgb_video_pipeline.py' not in command or status == 'Z':
            raise RuntimeError('RGB worker failed or PID changed; inspect its log')
        time.sleep(30)


def train():
    import random
    from collections import Counter, defaultdict
    import cv2
    import numpy as np
    import torch
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    import rgb_video_pipeline as rgb
    from tsm_video import TSMVideoNet, PRETRAINED, ARCHITECTURE

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    segments = rgb.read(rgb.OUT / 'segments.json')
    split = {s: [row for row in segments if row['split'] == s] for s in ['train', 'val', 'test']}
    inventory = {
        'segments_sha256': file_sha(rgb.OUT / 'segments.json'),
        'source_manifest_sha256': file_sha(rgb.OUT / 'source_manifest.json'),
        'pretrained_sha256': file_sha(PRETRAINED),
        'test_manifest_sha256': rgb.read(rgb.OUT / 'audit.json')['test_manifest_sha256'],
        'code_sha256': {name: file_sha(BASE / name) for name in
                        ['run_tsm_training.py', 'tsm_video.py', 'rgb_video_pipeline.py']},
    }
    plan = {'architecture': ARCHITECTURE, 'trials': TRIALS, 'inventory': inventory,
        'selection': 'Validation only across both TSM candidates and the existing selected GRU. Test only the final choice.',
        'input': {'steps': rgb.STEPS, 'sample_hz': rgb.HZ, 'size': rgb.SIZE,
                  'preprocessing': 'existing frame_tensor cache + ImageNet normalization; full scene RGB'},
        'acceptance': rgb.read(BASE / 'data/runs/acceptance_20261017.json'),
        'limitations': rgb.read(rgb.OUT / 'audit.json')['limits'] + [
            'Curled-up validation support is zero; no class-specific threshold can be validated.',
            'Curled-up test support is one source segment; passing it does not establish generalization.',
            'This model describes a scene, not independently tracked people in multi-person scenes.',
            'Segment-average offline accuracy does not validate causal stream smoothing or alarm latency.']}
    plan_path = RUN / 'plan.json'
    if plan_path.exists() and rgb.read(plan_path) != plan:
        raise ValueError('Experiment inputs or plan changed after freezing')
    save(plan_path, plan)

    def checkpoint_save(path, value):
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save(value, temporary)
        temporary.replace(path)

    all_rows = [{**window, 'id': seg['id'], 'allowed_labels': seg['allowed_labels'],
                 'dataset': seg['dataset'], 'group': seg['group']}
                for seg in segments for window in seg['windows']]
    train_rows = [{**window, 'id': seg['id'], 'allowed_labels': seg['allowed_labels'],
                   'dataset': seg['dataset'], 'group': seg['group']}
                  for seg in split['train'] for window in seg['windows']]
    if not train_rows or not split['val'] or not split['test']:
        raise ValueError('Missing training or held-out data')
    row_keys = [row['id'] + '/' + json.dumps(row['times']) for row in all_rows]
    key_to_index = {key: i for i, key in enumerate(row_keys)}
    if len(key_to_index) != len(row_keys):
        raise ValueError('Duplicate frozen window identity')

    class Windows(Dataset):
        def __init__(self, rows, features=None, augment=False):
            self.rows, self.cached, self.augment = rows, features, augment
            self.images = rgb.WindowDataset(rows, training=augment)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            if self.cached is None:
                return self.images[index]
            key = row['id'] + '/' + json.dumps(row['times'])
            value = torch.from_numpy(np.array(self.cached[key_to_index[key]], dtype=np.float32))
            mask = torch.zeros(len(rgb.LABELS), dtype=torch.bool)
            mask[[rgb.LABELS.index(label) for label in row['allowed_labels']]] = True
            return value, mask

    def evaluate(model, parts, features=None):
        rows = [{**w, 'id': s['id'], 'allowed_labels': s['allowed_labels']}
                for s in parts for w in s['windows']]
        loader = DataLoader(Windows(rows, features), batch_size=128 if features is not None else 2,
                            num_workers=0, shuffle=False)
        probabilities, position = defaultdict(list), 0
        model.eval()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            for values, _ in loader:
                probs = model(values.cuda()).float().softmax(1).cpu().numpy()
                if not np.isfinite(probs).all():
                    raise ValueError('Nonfinite validation/test predictions')
                for row, probability in zip(rows[position:position + len(values)], probs):
                    probabilities[row['id']].append(probability)
                position += len(values)
        return rgb.metrics(parts, probabilities)

    cache_path = RUN / 'kinetics_features.npy'
    if not cache_path.exists():
        torch.manual_seed(42)
        model = TSMVideoNet(pretrained=True).cuda().eval()
        temporary = RUN / 'kinetics_features.tmp.npy'
        features = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float16,
                                             shape=(len(all_rows), model.feature_size))
        loader = DataLoader(Windows(all_rows), batch_size=2, num_workers=0, shuffle=False)
        position = 0
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            for values, _ in loader:
                value = model.features(values.cuda()).float().cpu().numpy()
                if not np.isfinite(value).all():
                    raise ValueError('Nonfinite pretrained video features')
                features[position:position + len(value)] = value
                position += len(value)
                if position % 1000 == 0:
                    print('TSM KINETICS FEATURES', position, '/', len(all_rows), flush=True)
        features.flush()
        del features, model
        temporary.replace(cache_path)
        torch.cuda.empty_cache()
    features = np.load(cache_path, mmap_mode='r')
    if features.shape != (len(all_rows), TSMVideoNet.feature_size):
        raise ValueError('Cached feature shape changed')

    counts = Counter((tuple(r['allowed_labels']), r['dataset'], r['group']) for r in train_rows)
    groups = Counter((labels, dataset) for labels, dataset, group in counts)
    datasets = Counter(labels for labels, dataset in groups)
    weights = [(.3 if len(r['allowed_labels']) > 1 else 1.) /
               (counts[(tuple(r['allowed_labels']), r['dataset'], r['group'])] *
                groups[(tuple(r['allowed_labels']), r['dataset'])] * datasets[tuple(r['allowed_labels'])])
               for r in train_rows]
    candidates = []
    for trial in TRIALS:
        folder = RUN / trial['name']
        folder.mkdir(exist_ok=True)
        if (folder / 'validation.json').exists():
            result = rgb.read(folder / 'validation.json')
            candidates.append({'name': trial['name'], 'score': rgb.selection_score(result),
                               'weights': str(folder / 'best.pt'), 'family': 'tsm'})
            continue
        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)
        model = TSMVideoNet(trial['finetune'], pretrained=True).cuda()
        if trial['finetune']:
            initial = torch.load(RUN / 'frozen_tsm/best.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(initial['state_dict'])
            del initial
        optimizer = torch.optim.AdamW([
            {'params': model.classifier.parameters(), 'lr': trial['lr']},
            {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': 1e-5}],
            weight_decay=.01)
        scaler = torch.amp.GradScaler('cuda')
        best_score, best_epoch, history, first_epoch = -1., 0, [], 1
        resume_path = folder / 'resume.pt'
        if resume_path.exists():
            resume = torch.load(resume_path, map_location='cpu', weights_only=True)
            model.load_state_dict(resume['model'])
            optimizer.load_state_dict(resume['optimizer'])
            scaler.load_state_dict(resume['scaler'])
            best_score, best_epoch, history = resume['best_score'], resume['best_epoch'], resume['history']
            first_epoch = resume['epoch'] + 1
            del resume
        cached = None if trial['finetune'] else features
        for epoch in range(first_epoch, trial['epochs'] + 1):
            if history and history[-1]['epoch'] - best_epoch >= 6:
                break
            torch.manual_seed(42 + epoch)
            random.seed(42 + epoch)
            np.random.seed(42 + epoch)
            sampler = WeightedRandomSampler(weights, min(max(4096, len(train_rows)), 8192),
                replacement=True, generator=torch.Generator().manual_seed(42 + epoch))
            loader = DataLoader(Windows(train_rows, cached, augment=trial['finetune']),
                                batch_size=128 if cached is not None else 2, sampler=sampler, num_workers=0)
            accumulation = 1 if cached is not None else 4
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for index, (values, masks) in enumerate(loader):
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(values.cuda()).float()
                    loss = (torch.logsumexp(logits, 1) -
                            torch.logsumexp(logits.masked_fill(~masks.cuda(), -torch.inf), 1)).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                group_start = (index // accumulation) * accumulation
                group_size = min(accumulation, len(loader) - group_start)
                scaler.scale(loss / group_size).backward()
                if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()))
            validation = evaluate(model, split['val'], cached)
            score = rgb.selection_score(validation)
            record = {'epoch': epoch, 'loss': float(np.mean(losses)), 'validation_score': score,
                      'validation_target_accuracy': validation['target_accuracy_including_unknown']}
            history.append(record)
            print(trial['name'], json.dumps(record), flush=True)
            if score > best_score:
                best_score, best_epoch = score, epoch
                checkpoint_save(folder / 'best.pt', {
                    'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'labels': rgb.LABELS, 'steps': rgb.STEPS, 'sample_hz': rgb.HZ, 'size': rgb.SIZE,
                    'finetune': trial['finetune'], 'architecture': ARCHITECTURE,
                    'preprocessing': 'frame_tensor: fixed sqrt brightness + 5% border mask + letterbox; model normalizes RGB',
                    'best_epoch': best_epoch, 'inventory': inventory})
                save(folder / 'best_validation.json', validation)
            save(folder / 'history.json', history)
            checkpoint_save(resume_path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(), 'epoch': epoch, 'best_score': best_score,
                'best_epoch': best_epoch, 'history': history})
        result = rgb.read(folder / 'best_validation.json')
        save(folder / 'validation.json', result)
        save(folder / 'validation_errors_for_review.json',
             [row for row in result['segment_predictions'] if not row['correct']])
        candidates.append({'name': trial['name'], 'score': rgb.selection_score(result),
                           'weights': str(folder / 'best.pt'), 'family': 'tsm'})
        del model, optimizer, scaler
        torch.cuda.empty_cache()
    baseline = rgb.read(BASELINE / 'summary.json')
    baseline_validation = rgb.read(BASELINE / baseline['selected']['name'] / 'validation.json')
    if {row['id'] for row in baseline_validation['segment_predictions']} != {row['id'] for row in split['val']}:
        raise ValueError('Baseline validation and TSM validation segments differ')
    candidates.append({'name': baseline['selected']['name'], 'score': rgb.selection_score(baseline_validation),
                       'weights': baseline['weights'], 'family': 'yolo_gru'})
    selected = max(candidates, key=lambda row: row['score'])
    save(RUN / 'selection.json', {'selected': selected, 'candidates': candidates})
    if selected['family'] == 'tsm':
        checkpoint = torch.load(selected['weights'], map_location='cpu', weights_only=True)
        model = TSMVideoNet(checkpoint['finetune']).cuda()
        model.load_state_dict(checkpoint['state_dict'])
        del checkpoint
        test = evaluate(model, split['test'])
    else:
        test = rgb.read(BASELINE / 'test_metrics.json')
        if {row['id'] for row in test['segment_predictions']} != {row['id'] for row in split['test']}:
            raise ValueError('Baseline test and TSM test segments differ')
    save(RUN / 'test_metrics.json', test)
    summary = {'selected': selected, 'weights': selected['weights'], 'candidates': candidates,
        'acceptance': test['acceptance'],
        'test_target_accuracy_including_unknown': test['target_accuracy_including_unknown'],
        'target_recalls': {label: test['per_class'][label] for label in rgb.TARGETS},
        'public_thresholds_passed': test['public_thresholds_passed'],
        'deployment_acceptance_passed': False, 'limitations': plan['limitations'], 'inventory': inventory}
    save(RUN / 'summary.json', summary)
    print('TSM COMPARISON FINISHED', json.dumps(summary), flush=True)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'worker.lock').open('a') as singleton:
        try:
            fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another TSM worker is already running')
        if (RUN / 'summary.json').exists():
            print('Already completed', RUN, flush=True)
            return
        try:
            queued_code = {name: file_sha(BASE / name) for name in
                           ['run_tsm_training.py', 'tsm_video.py', 'rgb_video_pipeline.py']}
            save(RUN / 'queue.json', {'pid': os.getpid(), 'trials': TRIALS, 'code_sha256': queued_code,
                'acceptance': json.loads((BASE / 'data/runs/acceptance_20261017.json').read_text()),
                'wait_for': str(BASELINE / 'summary.json'), 'gpu_lock': str(BASE / 'data/runs/gpu_training.lock'),
                'state': 'waiting_for_existing_rgb_training'})
            wait_for_baseline()
            if any(file_sha(BASE / name) != digest for name, digest in queued_code.items()):
                raise RuntimeError('Training code changed while queued; review and restart the worker')
            with (BASE / 'data/runs/gpu_training.lock').open('a') as gpu:
                print('TSM WAITING GPU LOCK', flush=True)
                fcntl.flock(gpu, fcntl.LOCK_EX)
                train()
        except Exception as error:
            save(RUN / 'failure.json', {'type': type(error).__name__, 'message': str(error), 'pid': os.getpid()})
            raise


if __name__ == '__main__':
    main()
