#!/usr/bin/env python3
"""Train a small exploratory temporal action classifier on frozen pose features."""

import argparse
import copy
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from action_baseline import (ActionNet, FEATURES, SAMPLE_HZ, WINDOW, augment_windows,
                             body_only, windows_for_segment)


def metrics(truth, prediction, classes):
    confusion = np.zeros((classes, classes), dtype=int)
    for actual, predicted in zip(truth, prediction):
        confusion[actual, predicted] += 1
    diagonal = confusion.diagonal()
    precision = diagonal / np.maximum(confusion.sum(axis=0), 1)
    recall = diagonal / np.maximum(confusion.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return {'accuracy': float(diagonal.sum() / max(confusion.sum(), 1)),
            'macro_f1': float(f1.mean()), 'confusion': confusion.tolist(),
            'precision': precision.tolist(), 'recall': recall.tolist(), 'f1': f1.tolist(),
            'support': confusion.sum(axis=1).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prepared', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--body-only', action='store_true')
    parser.add_argument('--augment', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    torch.set_num_threads(4)
    clips = json.loads((args.prepared / 'prepared.json').read_text(encoding='utf-8'))
    labels = sorted({segment['label'] for clip in clips for segment in clip['segments']})
    source_sets = {split: {clip['source'] for clip in clips if clip['split'] == split}
                   for split in ('train', 'val')}
    if source_sets['train'] & source_sets['val']:
        raise ValueError('Source-video leakage between train and val')
    arrays = {split: {'x': [], 'y': [], 'clip': []} for split in ('train', 'val')}
    for clip in clips:
        with np.load(args.prepared / f'{clip["id"]}.npz') as raw:
            times, values = raw['time_s'], raw['features']
        for segment in clip['segments']:
            for _, window in windows_for_segment(times, values, segment['start_s'], segment['end_s']):
                data = arrays[clip['split']]
                data['x'].append(body_only(window) if args.body_only else window)
                data['y'].append(labels.index(segment['label']))
                data['clip'].append(clip['id'])
    counts = {}
    for split, data in arrays.items():
        if not data['x']:
            raise ValueError(f'No usable {split} windows')
        data['x'] = torch.from_numpy(np.stack(data['x']))
        data['y'] = torch.tensor(data['y'], dtype=torch.long)
        counts[split] = torch.bincount(data['y'], minlength=len(labels)).tolist()
        if any(count == 0 for count in counts[split]):
            raise ValueError(f'Missing class in {split}: {dict(zip(labels, counts[split]))}')
    weights = 1 / np.array(counts['train'], dtype=float)
    sampler = WeightedRandomSampler(weights[arrays['train']['y'].numpy()],
                                    num_samples=max(256, len(arrays['train']['y'])), replacement=True)
    loader = DataLoader(TensorDataset(arrays['train']['x'], arrays['train']['y']),
                        batch_size=32, sampler=sampler)
    device = torch.device(args.device)
    model = ActionNet(len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    criterion = torch.nn.CrossEntropyLoss()
    validation_x = arrays['val']['x'].to(device)
    validation_y = arrays['val']['y'].numpy()
    history = []
    best = None
    best_score = -1
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0
        for x, y in loader:
            if args.augment:
                x = torch.from_numpy(augment_windows(x.numpy(), rng))
                if args.body_only:
                    x[:, :, :10] = 0
                    x[:, :, 34:39] = 0
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            loss = criterion(logits, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            running += loss.item()
        model.eval()
        with torch.no_grad():
            prediction = model(validation_x).argmax(dim=1).cpu().numpy()
        result = metrics(validation_y, prediction, len(labels))
        history.append({'epoch': epoch, 'train_loss': running / len(loader),
                        'val_accuracy': result['accuracy'], 'val_macro_f1': result['macro_f1']})
        if result['macro_f1'] > best_score:
            best_score, best_epoch = result['macro_f1'], epoch
            best = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps(history[-1]), flush=True)
        if epoch - best_epoch >= 15:
            break
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        prediction = model(validation_x).argmax(dim=1).cpu().numpy()
        train_prediction = model(arrays['train']['x'].to(device)).argmax(dim=1).cpu().numpy()
    torch.save({'state_dict': {key: value.cpu() for key, value in best.items()},
                'labels': labels, 'sample_hz': SAMPLE_HZ, 'window': WINDOW, 'features': FEATURES,
                'pose_model': 'yolo26n-pose.pt', 'purpose': 'exploratory baseline',
                'feature_mode': 'body_only' if args.body_only else 'full_pose',
                'augmentation': args.augment,
                'best_epoch': best_epoch}, args.output / 'action_baseline.pt')
    report = {'labels': labels, 'window_counts': counts,
               'feature_mode': 'body_only' if args.body_only else 'full_pose',
               'augmentation': args.augment,
               'train': metrics(arrays['train']['y'].numpy(), train_prediction, len(labels)),
               'validation': metrics(validation_y, prediction, len(labels)),
               'best_epoch': best_epoch, 'epochs_run': len(history),
               'validation_clip_ids': sorted(set(arrays['val']['clip'])),
               'validation_predictions': [{'clip': clip, 'truth': labels[int(actual)],
                                           'prediction': labels[int(predicted)]}
                                          for clip, actual, predicted in zip(arrays['val']['clip'], validation_y, prediction)],
               'limitations': ['Validation was used for checkpoint selection; no independent test set.',
                               'Videos do not overlap across splits, but identities and original source groups are unverified.',
                               'Windows overlap within each split and are not independent observations.',
                               'Intervals were conservatively labelled from visual samples, not precise per-frame ground truth.',
                               'Small downloaded-video dataset; ESP32 camera and fire-scene performance untested.',
                               'No real bending, background/no-person, or open-set class was trained.',
                               'Pose missingness and scene-specific framing can create shortcuts.']}
    (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (args.output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    print(json.dumps({'model': str(args.output / 'action_baseline.pt'), 'labels': labels,
                      'best_epoch': best_epoch, 'validation': report['validation']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
