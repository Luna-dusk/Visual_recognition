#!/usr/bin/env python3
"""Train an exploratory frozen-YOLO + static-posture MLP from reviewed sources."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from static_posture import (ALIASES, POSTURES, STATIC_DIM, StaticPostureNet,
                            augment_static, features_from_person, static_features)


def real_samples(prepared, max_per_clip=12):
    records = json.loads((prepared / 'prepared.json').read_text())
    samples = {'train': [], 'val': [], 'coverage': []}
    for clip in records:
        if clip['split'] not in {'train', 'val'}:
            continue
        with np.load(prepared / (clip['id'] + '.npz')) as data:
            times, vectors = data['time_s'].copy(), data['features'].copy()
        for segment in clip['segments']:
            label = ALIASES.get(segment['label'], segment['label'])
            if label not in {'standing', 'sitting', 'prone', 'curled_up'}:
                # Repeated squat cycles are not labelled as held squat frames.
                continue
            inside = (times >= segment['start_s']) & (times <= segment['end_s'])
            positions = np.flatnonzero(inside & (vectors[:, 55] == 1))
            coverage = {'group': clip['id'], 'source': clip['source'], 'split': clip['split'],
                        'label': label, 'frames_in_reviewed_interval': int(inside.sum()),
                        'valid_single_person_pose_frames': len(positions), 'selected_frames': 0}
            samples['coverage'].append(coverage)
            if not len(positions):
                continue
            positions = positions[np.unique(np.linspace(0, len(positions)-1,
                                           min(max_per_clip, len(positions))).round().astype(int))]
            coverage['selected_frames'] = len(positions)
            for index in positions:
                samples[clip['split']].append({'id': f"{clip['id']}@{times[index]:.3f}",
                    'group': clip['id'], 'source': clip['source'], 'time_s': float(times[index]),
                    'label': label, 'kind': 'real_video_frame', 'source_sha256': clip.get('source_sha256'),
                    'label_basis': clip.get('label_basis', 'reviewed video interval'),
                    'feature': static_features(vectors[index])})
    return samples


def evaluate(model, rows, device, threshold):
    if not rows:
        return {'samples': 0}
    with torch.no_grad():
        probabilities = model(torch.from_numpy(np.stack([x['feature'] for x in rows])).to(device)).softmax(1).cpu().numpy()
    predictions = probabilities.argmax(1)
    truth = np.array([POSTURES.index(x['label']) for x in rows])
    matrix = np.zeros((len(POSTURES), len(POSTURES)), dtype=int)
    np.add.at(matrix, (truth, predictions), 1)
    accepted = probabilities.max(1) >= threshold
    output = []
    for row, scores, prediction, is_accepted in zip(rows, probabilities, predictions, accepted):
        output.append({**{k:v for k,v in row.items() if k != 'feature'},
                       'raw_label': POSTURES[int(prediction)],
                       'label_at_threshold': POSTURES[int(prediction)] if is_accepted else 'unknown_low_confidence',
                       'uncalibrated_softmax': float(scores.max())})
    groups = []
    # A synthetic generation batch contains several classes. A video majority
    # only has meaning for the individually labelled real video intervals.
    for group in sorted({row['group'] for row in rows if row['kind'] == 'real_video_frame'}):
        selected = [row for row in output if row['group'] == group]
        majority = Counter(row['raw_label'] for row in selected).most_common(1)[0][0]
        groups.append({'group': group, 'source': selected[0]['source'], 'label': selected[0]['label'],
                       'samples': len(selected), 'majority_raw_label': majority,
                       'majority_correct': majority == selected[0]['label'],
                       'raw_accuracy': sum(row['label'] == row['raw_label'] for row in selected)/len(selected)})
    return {'samples': len(rows), 'labels': POSTURES, 'confusion_matrix': matrix.tolist(),
            'support': Counter(row['label'] for row in rows), 'raw_accuracy': float((predictions == truth).mean()),
            'uncalibrated_threshold': threshold, 'threshold_coverage': float(accepted.mean()),
            'correct_and_accepted_rate': float(((predictions == truth) & accepted).mean()),
            'accuracy_among_accepted': float((predictions[accepted] == truth[accepted]).mean()) if accepted.any() else None,
            'groups': groups, 'predictions': output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', required=True, type=Path)
    parser.add_argument('--prepared-real', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--threshold', type=float, default=.7)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory; existing runs must not be overwritten')
    if args.epochs < 1 or not 0 <= args.threshold <= 1:
        parser.error('Invalid epochs or threshold')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    reviewed = json.loads((args.audit / 'reviewed_manifest.json').read_text())
    synthetic, negatives = [], []
    for image in reviewed:
        if image.get('visual_review') != 'initial_review_completed':
            raise ValueError('Every supplied image requires initial visual review')
        if len(image['people']) != 1:
            continue
        vector = features_from_person(image['people'][0])
        if vector is None:
            continue
        row = {'id': image['id'], 'group': 'synthetic_batch', 'source': image['source'],
               'sha256': image['sha256'], 'kind': 'synthetic_image',
               'label': ALIASES.get(image['candidate_label'], image['candidate_label']), 'feature': vector}
        if image['static_training_candidate']:
            synthetic.append(row)
        elif not image['posture_label_supported']:
            negatives.append({**row, 'label': 'supine_bent_knees'})
    real = real_samples(args.prepared_real)
    training = synthetic + real['train']
    labels = np.array([POSTURES.index(row['label']) for row in training])
    if set(labels.tolist()) != set(range(len(POSTURES))):
        raise ValueError('All six classes need at least one training example')
    train_sources = {row['source'] for row in training}
    if train_sources & {row['source'] for row in real['val']}:
        raise ValueError('Source video overlaps training and diagnostic evaluation')
    x = np.stack([row['feature'] for row in training])
    class_counts = np.bincount(labels, minlength=len(POSTURES))
    probabilities = 1 / class_counts[labels]
    probabilities /= probabilities.sum()
    model = StaticPostureNet().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    history = []
    # Fixed schedule set before diagnostic evaluation. No validation-based selection.
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for _ in range(4):
            indices = rng.choice(len(training), 64, p=probabilities)
            batch = torch.from_numpy(augment_static(x[indices], rng)).to(args.device)
            target = torch.from_numpy(labels[indices]).to(args.device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(batch), target)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append({'epoch': epoch + 1, 'training_loss': float(np.mean(losses))})
        if (epoch+1) % 50 == 0:
            print(json.dumps(history[-1]), flush=True)
    model.eval()
    args.output.mkdir(parents=True)
    checkpoint = {'task': 'static_posture', 'feature_dim': STATIC_DIM, 'labels': POSTURES,
                  'model_state': {key:value.cpu() for key,value in model.state_dict().items()},
                  'epochs': args.epochs, 'seed': 42, 'threshold': args.threshold,
                  'pose_model': 'yolo26n-pose.pt', 'pose_imgsz': 640,
                  'pose_box_confidence': .25,
                  'warning': 'Experimental static six-class model. Does not identify falls, running, walking, duration, illness or thermal presence.'}
    torch.save(checkpoint, args.output / 'static_posture.pt')
    metrics = {'task': 'static_posture', 'stage': 'exploratory prototype, not deployment',
               'training_counts': {'synthetic_images': len(synthetic), 'real_video_frames': len(real['train']),
                                   'total': len(training), 'by_class': Counter(row['label'] for row in training)},
               'fixed_training_schedule': {'epochs': args.epochs, 'seed': 42, 'steps_per_epoch': 4, 'batch_size': 64},
               'training_fit_only': evaluate(model, training, args.device, args.threshold),
               'real_video_diagnostic': evaluate(model, real['val'], args.device, args.threshold),
               'real_video_pose_coverage': real['coverage'],
               'limitations': ['Evaluation videos were previously inspected and used for earlier temporal experiments; this is not an independent final test.',
                              'Frames from one video are correlated; video group counts matter.',
                              'Real diagnostic labels cover only four classes; bending and held squat have no real labelled evaluation.',
                              'Unknown identity/capture groups and approximate interval labels remain limitations.',
                              'Softmax threshold is uncalibrated. High confidence does not establish correctness.']}
    # These postures are outside the six trained classes; record output behaviour,
    # never compare them to an invented in-class ground truth.
    if negatives:
        with torch.no_grad():
            scores = model(torch.from_numpy(np.stack([x['feature'] for x in negatives])).to(args.device)).softmax(1).cpu().numpy()
        metrics['out_of_class_supine_challenge'] = [{**{k:v for k,v in row.items() if k != 'feature'},
                'raw_label': POSTURES[int(score.argmax())], 'uncalibrated_softmax': float(score.max()),
                'label_at_threshold': POSTURES[int(score.argmax())] if score.max() >= args.threshold else 'unknown_low_confidence'}
                for row,score in zip(negatives,scores)]
    for name, value in [('metrics.json', metrics), ('history.json', history),
                        ('training_manifest.json', [{k:v for k,v in row.items() if k != 'feature'} for row in training])]:
        (args.output / name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'checkpoint': str(args.output/'static_posture.pt'), 'training_counts': metrics['training_counts'],
                      'diagnostic_frames': metrics['real_video_diagnostic'].get('samples'),
                      'diagnostic_raw_accuracy': metrics['real_video_diagnostic'].get('raw_accuracy')},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
