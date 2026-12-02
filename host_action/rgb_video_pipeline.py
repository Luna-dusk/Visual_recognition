"""Public RGB video training without requiring successful skeleton extraction.

Freeze original source splits; add only visually reviewed ASTime intervals.
All labelled test segments stay in the denominator, including decode failures.
"""
import argparse
import fcntl
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from ultralytics import YOLO

import prepare_merged_actions as merged
from prepare_merged_actions import ACTIONS, BASE, read, save

OUT = BASE / 'data/prepared/rgb_video_20261017'
RUN = BASE / 'data/runs/rgb_video_20261017'
LABELS = ACTIONS + ['background']
TARGETS = read(BASE / 'data/runs/acceptance_20261017.json')['targets']
STEPS, HZ, SIZE = 8, 6., 224
TRIALS = [
    {'name': 'frozen_gru', 'epochs': 40, 'finetune': False, 'lr': .001},
    {'name': 'finetuned_gru', 'epochs': 35, 'finetune': True, 'lr': .0003},
]


def window_times(start, end, count=3):
    """Only sample labelled context; do not pad short videos with future frames."""
    duration = (STEPS - 1) / HZ
    if end - start < .6:
        return []
    # A short labelled segment is observed at a slower playback sampling rate.
    # Image repetition is reserved for explicitly static photographs.
    span = min(duration, end - start)
    beginnings = np.linspace(start, end - span, count)
    return [np.linspace(float(t), float(t + span), STEPS).tolist()
            for t in sorted(set(np.round(beginnings, 5)))]


def sources():
    rows = read(BASE / 'data/prepared/reviewed_actions_20261017/source_manifest.json')
    rows = [r for r in rows if r['dataset'] not in {'Local', 'Synthetic'}]
    # These new subjects have never entered earlier training. The assignment is
    # fixed before any model result and shared by every camera/session per actor.
    reviewed = BASE / 'data/external/astime/reviewed_intervals_20261017.json'
    if reviewed.exists():
        for item in read(reviewed)['accepted']:
            rows.append({
                'id': hashlib.sha256(item['source'].encode()).hexdigest()[:20],
                'source': item['source'], 'dataset': 'ASTime',
                'group': 'astime_' + item['subject'], 'split': item['split'],
                'kind': 'video', 'source_sha256': item['sha256'],
                'segments': item['segments']})
    assigned, hashes = defaultdict(set), defaultdict(set)
    for row in rows:
        assigned[row['group']].add(row['split'])
        if row.get('source_sha256'):
            hashes[row['source_sha256']].add(row['split'])
    if any(len(v) > 1 for v in assigned.values()) or any(len(v) > 1 for v in hashes.values()):
        raise ValueError('Source/group leakage in RGB video manifest')
    return rows


def definitions(row, urfall):
    if row['kind'] != 'cached':
        return row['segments']
    original = urfall[Path(row['source']).name.removesuffix('-cam0-rgb')]
    frames = original['frames']
    if len(frames) != len(row['frame_allowed_labels']):
        raise ValueError('URFall timestamp/label alignment')
    segments, beginning, allowed = [], 0, row['frame_allowed_labels'][0]
    for index in range(1, len(frames) + 1):
        current = row['frame_allowed_labels'][index] if index < len(frames) else None
        if current != allowed:
            segments.append({'start_s': frames[beginning]['time_s'],
                'end_s': frames[index - 1]['time_s'], 'allowed_labels': allowed,
                'basis': 'Previously timestamp-checked URFall frame labels; broad labels remain partial'})
            beginning, allowed = index, current
    return segments


def frame_tensor(image):
    """Same deterministic brightness and letterbox preprocessing for every split."""
    # Mask only a narrow top/bottom border to reduce exported text shortcuts.
    image = image.copy()
    border = max(1, round(image.shape[0] * .05))
    image[:border] = 0
    image[-border:] = 0
    image = cv2.LUT(image, np.round(np.sqrt(np.arange(256) / 255) * 255).astype(np.uint8))
    image = merged.square(image, SIZE)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prepare_record(row, urfall):
    destination = OUT / 'records' / (row['id'] + '.json')
    if destination.exists():
        previous = read(destination)
        if previous['source_record_sha256'] == hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest():
            return previous
        raise ValueError('Source record changed after freezing; choose a new experiment directory')
    capture = None
    is_image = row['kind'] == 'image'
    is_cached = row['kind'] == 'cached'
    error = None
    fps, duration, static_image = None, None, None
    if is_image:
        static_image = cv2.imread(row['source'])
    elif not is_cached:
        merged.OUT = BASE / 'data/prepared/reviewed_actions_20261017'
        capture = cv2.VideoCapture(merged.compatible_video(row))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps and np.isfinite(fps):
            duration = (capture.get(cv2.CAP_PROP_FRAME_COUNT) - 1) / fps
        else:
            error = 'invalid video frame rate'
    definition = definitions(row, urfall)
    segments, requests = [], {}
    for index, seg in enumerate(definition):
        start, end = float(seg['start_s']), float(seg['end_s'])
        if not is_image:
            start += .05
            end -= .05
            if duration is not None:
                end = min(end, duration)
        # Retain all semantic segments even when no window can be decoded.
        windows = [[0.] * STEPS] if is_image else window_times(start, end)
        item = {**seg, 'id': row['id'] + ':' + str(index), 'clip': row['id'],
            'dataset': row['dataset'], 'source': row['source'], 'group': row['group'],
            'split': row['split'], 'windows': []}
        for window in windows:
            keys = [round(t, 5) for t in window]
            for key in keys:
                requests[key] = None
            item['windows'].append({'times': keys})
        segments.append(item)
    cached_frames = urfall[Path(row['source']).name.removesuffix('-cam0-rgb')]['frames'] if is_cached else []
    previous_index = -1
    previous_image = None
    for timestamp in sorted(requests):
        image = None
        if is_image:
            image = static_image
        elif is_cached:
            nearest = min(cached_frames, key=lambda f: abs(f['time_s'] - timestamp))
            if abs(nearest['time_s'] - timestamp) <= .061:
                image = cv2.imread(nearest['path'])
        elif error is None:
            index = max(0, round(timestamp * fps))
            if index == previous_index:
                image = previous_image
            else:
                if index < previous_index or index - previous_index > fps * 2:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                else:
                    for _ in range(max(0, index - previous_index - 1)):
                        if not capture.grab():
                            break
                ok, decoded = capture.read()
                image = decoded if ok else None
                previous_index, previous_image = index, image
            if image is not None and row['kind'] == 'caviar':
                annotation = row['annotated_frames'].get(str(index), row['annotated_frames'].get(index))
                if annotation is None:
                    image = None
                else:
                    x1, y1, x2, y2 = annotation['box']
                    image = image[max(0, int(y1)):min(image.shape[0], int(y2)),
                                  max(0, int(x1)):min(image.shape[1], int(x2))]
        if image is not None and image.size:
            target = OUT / 'frames' / row['id'] / (f'{timestamp:.5f}.jpg')
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(target), cv2.cvtColor(frame_tensor(image), cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise OSError('Could not write frame')
            requests[timestamp] = str(target)
    if capture is not None:
        capture.release()
    for seg in segments:
        valid = []
        for window in seg['windows']:
            files = [requests[t] for t in window['times']]
            if all(files):
                valid.append({**window, 'files': files})
        seg['windows'] = valid
    result = {'source_record_sha256': hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest(),
              'id': row['id'], 'segments': segments, 'error': error,
              'requested_frames': len(requests), 'decoded_frames': sum(p is not None for p in requests.values())}
    save(destination, result)
    return result


def prepare(limit=None):
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rows = sources()
    urfall = {r['id']: r for r in read(BASE / 'data/prepared/urfall_pose_20261017/source_manifest.json')}
    save(OUT / 'source_manifest.json', rows)
    records = []
    for index, row in enumerate(rows[:limit] if limit else rows, 1):
        records.append(prepare_record(row, urfall))
        if index % 100 == 0:
            print('RGB CACHE', index, '/', len(rows), flush=True)
    segments = [s for r in records for s in r['segments']]
    if limit:
        return segments
    save(OUT / 'segments.json', segments)
    save(OUT / 'audit.json', {
        'segments': dict(Counter(s['split'] for s in segments)),
        'fine_classes': {split: dict(Counter(s['allowed_labels'][0] for s in segments
             if s['split'] == split and len(s['allowed_labels']) == 1)) for split in ['train', 'val', 'test']},
        'unknown_segments': dict(Counter(s['split'] for s in segments if not s['windows'])),
        'test_manifest_sha256': hashlib.sha256(json.dumps([s for s in segments if s['split'] == 'test'],
                                                  sort_keys=True).encode()).hexdigest(),
        'no_pose_detection_required': True, 'public_data_only': True,
        'limits': ['Held-out original source groups retained; unknown actors in some datasets remain a limitation.',
                   'Clip-level HMDB/XRF labels are weak temporal labels.',
                   'ASTime fine-pose intervals are provisional visual annotations, not publisher fine labels.',
                   'New ASTime rare-pose challenge uses explicitly frozen actor groups.',
                   'Public footage only; no live ESP32, empty fire scenes or thermal fusion validation.']})
    print('RGB PREPARED', read(OUT / 'audit.json'), flush=True)
    return segments


class WindowDataset(Dataset):
    def __init__(self, rows, training=False, embeddings=None):
        self.rows, self.training, self.embeddings = rows, training, embeddings

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.embeddings is not None:
            lookup, values = self.embeddings
            value = torch.from_numpy(np.array(values[[lookup[p] for p in row['files']]], dtype=np.float32))
        else:
            frames = []
            for path in row['files']:
                image = cv2.imread(path)
                if image is None:
                    raise OSError('Frozen cache frame unreadable: ' + path)
                frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            value = torch.from_numpy(np.stack(frames).transpose(0, 3, 1, 2).copy()).float() / 255.
        if self.training and self.embeddings is None:
            if random.random() < .5:
                value = value.flip(-1)
            value = (value * random.uniform(.7, 1.3)).clamp_(0, 1)
        mask = torch.zeros(len(LABELS), dtype=torch.bool)
        mask[[LABELS.index(label) for label in row['allowed_labels']]] = True
        return value, mask


class VideoNet(nn.Module):
    def __init__(self, finetune=False):
        super().__init__()
        original = YOLO(str(BASE / 'weights/yolo26n-cls.pt')).model.model
        if any(layer.f != -1 for layer in original):
            raise ValueError('Backbone is not sequential; route explicitly before use')
        head = original[-1]
        self.backbone = nn.Sequential(*list(original[:-1]), head.conv, head.pool, nn.Flatten())
        self.project = nn.Sequential(nn.LayerNorm(1280), nn.Linear(1280, 192), nn.GELU(), nn.Dropout(.25))
        self.temporal = nn.GRU(192, 128, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(.3), nn.Linear(128 * 2 + 192, len(LABELS)))
        self.finetune = finetune
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        if finetune:
            for layer in list(self.backbone)[8:11]:
                for parameter in layer.parameters():
                    parameter.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        # Keep pretrained BN running statistics fixed on highly correlated frames.
        self.backbone.eval()
        return self

    def forward(self, value):
        if value.ndim == 3:
            features = value
        else:
            batch, steps = value.shape[:2]
            features = self.backbone(value.flatten(0, 1)).reshape(batch, steps, 1280)
        features = self.project(features)
        temporal, _ = self.temporal(features)
        motion = features.diff(dim=1).abs().mean(1)
        return self.classifier(torch.cat([temporal.mean(1), temporal.amax(1), motion], 1))


def metrics(segments, probabilities):
    acceptance = read(BASE / 'data/runs/acceptance_20261017.json')
    if acceptance['targets'] != TARGETS or acceptance['unknown_counts_as_failure'] is not True:
        raise ValueError('Acceptance targets or missing-prediction policy changed')
    accuracy_min = float(acceptance['overall_accuracy_min'])
    recall_min = float(acceptance['per_target_recall_min'])
    if not (0 < accuracy_min <= 1 and 0 < recall_min <= 1):
        raise ValueError('Invalid acceptance thresholds')
    n = len(LABELS)
    matrix = np.zeros((n, n + 1), int)
    details = []
    for seg in segments:
        values = probabilities.get(seg['id'], [])
        average = np.mean(values, axis=0) if values else None
        prediction = int(average.argmax()) if average is not None else n
        allowed = seg['allowed_labels']
        if len(allowed) == 1:
            matrix[LABELS.index(allowed[0]), prediction] += 1
        details.append({**{k: v for k, v in seg.items() if k != 'windows'},
            'prediction': LABELS[prediction] if prediction < n else None,
            'usable_windows': len(values), 'correct': prediction < n and LABELS[prediction] in allowed})
    support = matrix.sum(1)
    correct = matrix[:, :n].diagonal()
    per_class = {label: {'support': int(support[i]),
        'recall': float(correct[i] / support[i]) if support[i] else None} for i, label in enumerate(LABELS)}
    indices = [LABELS.index(label) for label in TARGETS]
    total, right = int(support[indices].sum()), int(correct[indices].sum())
    accuracy = right / total if total else None
    coverage = all(per_class[label]['support'] > 0 for label in TARGETS)
    passed = coverage and accuracy is not None and accuracy >= accuracy_min and all(
        per_class[label]['recall'] >= recall_min for label in TARGETS)
    negative = [d for d in details if 'fall_event' not in d['allowed_labels']]
    return {'acceptance': acceptance, 'fine_segment_count': int(support.sum()),
        'all_fine_accuracy_including_unknown': float(correct.sum() / support.sum()) if support.sum() else None,
        'target_segment_count': total, 'target_accuracy_including_unknown': accuracy,
        'all_seven_targets_supported': coverage, 'per_class': per_class,
        'confusion_matrix': matrix.tolist(), 'rows': LABELS, 'columns': LABELS + ['unknown'],
        'unknown_fine_segments': int(matrix[:, -1].sum()), 'public_thresholds_passed': bool(passed),
        'fall_false_positive_segments': sum(d['prediction'] == 'fall_event' for d in negative),
        'fall_negative_segments': len(negative), 'segment_predictions': details}


def evaluate(model, segments, embeddings=None):
    model.eval()
    rows = [{**window, 'id': seg['id'], 'allowed_labels': seg['allowed_labels']}
            for seg in segments for window in seg['windows']]
    loader = DataLoader(WindowDataset(rows, embeddings=embeddings), batch_size=128 if embeddings else 8,
                        shuffle=False, num_workers=0)
    probabilities = defaultdict(list)
    position = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for value, _ in loader:
            probs = model(value.cuda()).float().softmax(1).cpu().numpy()
            for row, prob in zip(rows[position:position + len(value)], probs):
                probabilities[row['id']].append(prob)
            position += len(value)
    return metrics(segments, probabilities)


def cache_embeddings(model, segments):
    """Cache only the unchanged pretrained ImageNet backbone, never task-fitted features."""
    model.backbone.eval()
    index_file, data_file = OUT / 'embedding_paths.json', OUT / 'embeddings.npy'
    paths = sorted({path for seg in segments for window in seg['windows'] for path in window['files']})
    if index_file.exists():
        if read(index_file) != paths:
            raise ValueError('Frozen embedding cache inventory changed')
    else:
        temporary = OUT / 'embeddings.tmp.npy'
        values = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float16, shape=(len(paths), 1280))
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            for start in range(0, len(paths), 64):
                images = []
                for path in paths[start:start + 64]:
                    image = cv2.imread(path)
                    if image is None:
                        raise OSError('Cache frame unreadable: ' + path)
                    images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                batch = torch.from_numpy(np.stack(images).transpose(0, 3, 1, 2).copy()).cuda().float() / 255.
                result = model.backbone(batch).cpu().numpy()
                if not np.isfinite(result).all():
                    raise ValueError('Nonfinite pretrained embedding')
                values[start:start + len(images)] = result
                if start % 8192 == 0:
                    print('RGB EMBEDDINGS', start, '/', len(paths), flush=True)
        values.flush()
        del values
        temporary.replace(data_file)
        save(index_file, paths)
    return ({path: i for i, path in enumerate(paths)}, np.load(data_file, mmap_mode='r'))


def selection_score(result):
    recalls = [result['per_class'][label]['recall'] for label in TARGETS]
    known = [v for v in recalls if v is not None]
    return .5 * (result['target_accuracy_including_unknown'] or 0.) + .5 * (float(np.mean(known)) if known else 0.)


def train(segments):
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'summary.json').exists():
        print('Already completed', RUN, flush=True)
        return
    save(RUN / 'plan.json', {'trials': TRIALS, 'labels': LABELS, 'targets': TARGETS,
        'steps': STEPS, 'sample_hz': HZ, 'input_size': SIZE,
        'selection': 'Two prespecified candidates; validation only; test once for chosen model',
        'acceptance': read(BASE / 'data/runs/acceptance_20261017.json')})
    splits = {split: [s for s in segments if s['split'] == split] for split in ['train', 'val', 'test']}
    rows = [{**window, 'allowed_labels': seg['allowed_labels'], 'dataset': seg['dataset'], 'group': seg['group']}
            for seg in splits['train'] for window in seg['windows']]
    if not rows or not splits['val'] or not splits['test']:
        raise ValueError('Missing required split')
    counts = Counter((tuple(r['allowed_labels']), r['dataset'], r['group']) for r in rows)
    groups = Counter((labels, dataset) for labels, dataset, group in counts)
    datasets = Counter(labels for labels, dataset in groups)
    weights = [(0.3 if len(r['allowed_labels']) > 1 else 1.) /
        (counts[(tuple(r['allowed_labels']), r['dataset'], r['group'])] *
         groups[(tuple(r['allowed_labels']), r['dataset'])] * datasets[tuple(r['allowed_labels'])]) for r in rows]
    with (BASE / 'data/runs/gpu_training.lock').open('a') as lock:
        print('RGB VIDEO WAITING GPU LOCK', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        torch.set_num_threads(3)
        candidates = []
        for trial in TRIALS:
            folder = RUN / trial['name']
            folder.mkdir(exist_ok=True)
            if (folder / 'validation.json').exists():
                result = read(folder / 'validation.json')
                candidates.append({'name': trial['name'], 'score': selection_score(result)})
                continue
            torch.manual_seed(42)
            np.random.seed(42)
            random.seed(42)
            model = VideoNet(trial['finetune']).cuda()
            embeddings = None if trial['finetune'] else cache_embeddings(model, segments)
            if trial['finetune'] and (RUN / 'frozen_gru/best.pt').exists():
                model.load_state_dict(torch.load(RUN / 'frozen_gru/best.pt', map_location='cpu', weights_only=True)['state_dict'])
            head = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith('backbone.')]
            backbone = [p for name, p in model.named_parameters() if p.requires_grad and name.startswith('backbone.')]
            optimizer = torch.optim.AdamW([{'params': head, 'lr': trial['lr']},
                {'params': backbone, 'lr': .00001}], weight_decay=.01)
            scaler = torch.amp.GradScaler('cuda')
            best_score, best_epoch, history = -1., 0, []
            sampler = WeightedRandomSampler(weights, min(max(4096, len(rows)), 16000), replacement=True,
                                              generator=torch.Generator().manual_seed(42))
            loader = DataLoader(WindowDataset(rows, training=True, embeddings=embeddings),
                                batch_size=128 if embeddings else 8, sampler=sampler, num_workers=0)
            for epoch in range(1, trial['epochs'] + 1):
                model.train()
                losses = []
                for values, masks in loader:
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda', dtype=torch.float16):
                        logits = model(values.cuda()).float()
                        allowed = masks.cuda()
                        loss = (torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~allowed, -torch.inf), 1)).mean()
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                    scaler.step(optimizer)
                    scaler.update()
                    losses.append(float(loss.detach()))
                validation = evaluate(model, splits['val'], embeddings=embeddings)
                score = selection_score(validation)
                record = {'epoch': epoch, 'loss': float(np.mean(losses)), 'validation_score': score,
                    'validation_target_accuracy': validation['target_accuracy_including_unknown']}
                history.append(record)
                save(folder / 'history.json', history)
                print(trial['name'], json.dumps(record), flush=True)
                if score > best_score:
                    best_score, best_epoch = score, epoch
                    checkpoint = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'labels': LABELS, 'steps': STEPS, 'sample_hz': HZ, 'size': SIZE,
                        'best_epoch': best_epoch, 'finetune': trial['finetune'],
                        'preprocessing': 'frame_tensor: fixed sqrt brightness + 5% border mask + letterbox'}
                    torch.save(checkpoint, folder / 'best.pt')
                    save(folder / 'best_validation.json', validation)
                if epoch - best_epoch >= 8:
                    break
            result = read(folder / 'best_validation.json')
            save(folder / 'validation.json', result)
            candidates.append({'name': trial['name'], 'score': selection_score(result)})
            del model
            torch.cuda.empty_cache()
        chosen = max(candidates, key=lambda r: r['score'])
        path = RUN / chosen['name'] / 'best.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model = VideoNet(checkpoint['finetune']).cuda()
        model.load_state_dict(checkpoint['state_dict'])
        test = evaluate(model, splits['test'])
        save(RUN / 'test_metrics.json', test)
        summary = {'selected': chosen, 'weights': str(path), 'candidates': candidates,
            'acceptance': test['acceptance'],
            'test_target_accuracy_including_unknown': test['target_accuracy_including_unknown'],
            'target_recalls': {label: test['per_class'][label] for label in TARGETS},
            'public_thresholds_passed': test['public_thresholds_passed'],
            'deployment_acceptance_passed': False,
            'remaining': ([] if test['public_thresholds_passed'] else ['Public thresholds or target test coverage not yet met']) +
                ['No ESP32/fire-scene/thermal-fusion acceptance performed'],
            'audit': str(OUT / 'audit.json')}
        save(RUN / 'summary.json', summary)
        print('RGB VIDEO FINISHED', json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.limit and not args.prepare_only:
        parser.error('--limit is only for preparation smoke checks')
    segments = read(OUT / 'segments.json') if (OUT / 'segments.json').exists() and not args.limit else prepare(args.limit)
    if not args.prepare_only:
        train(segments)


if __name__ == '__main__':
    main()
