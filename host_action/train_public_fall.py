"""Train and evaluate a causal 1.5-second YOLO-pose fall-event classifier."""
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from action_baseline import ActionNet, augment_windows, body_only, windows_for_segment
from train_action import metrics

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / 'data/runs/urfall_tcn_20261017'
LABELS = ['non_fall_activity', 'fall_event']
STEPS = 16


def window_label(kind, interval, start, end):
    """An ADL transition is not a fall. A fall is an event inside the trailing window."""
    return int(kind == 'fall' and interval is not None and end >= interval[0] and start <= interval[1])


def build_arrays():
    prepared = BASE / 'data/prepared/urfall_pose_20261017'
    clips = json.loads((prepared / 'prepared.json').read_text())
    if len(clips) != 70:
        raise ValueError('UR Fall preparation has not completed')
    rows, groups = defaultdict(list), defaultdict(list)
    for clip in clips:
        split = clip['split']
        with np.load(prepared / f"{clip['id']}.npz") as data:
            times, values = data['time_s'], data['features']
        group = {'id': clip['id'], 'kind': clip['kind'], 'source': clip['source'],
                 'truth_event': clip['kind'] == 'fall', 'sampled_frames': clip['sampled_frames'],
                 'accepted_person_frames': clip['accepted_person_frames'],
                 'published_transition_s': clip['transition_interval_s']}
        groups[split].append(group)
        for beginning, window in windows_for_segment(times, values, times[0], times[-1], window_steps=STEPS):
            label = window_label(clip['kind'], clip['transition_interval_s'], beginning, beginning+1.5)
            rows[split].append({'group': clip['id'], 'source': clip['source'], 'start_s': beginning,
                                'label': label, 'feature': body_only(window), 'dataset': 'urfall'})
    # Existing manually reviewed local training intervals add normal lying/curled
    # hard negatives. Local validation clips remain diagnostic only.
    prepared = BASE / 'data/prepared/first_baseline_20261016'
    for clip in json.loads((prepared / 'prepared.json').read_text()):
        if clip['split'] not in {'train', 'val'}:
            continue
        split = 'train' if clip['split'] == 'train' else 'local_diagnostic'
        with np.load(prepared / f"{clip['id']}.npz") as data:
            times, values = data['time_s'], data['features']
        for index, segment in enumerate(clip['segments']):
            group_id = f"local_{clip['id']}_{index}"
            label = int(segment['label'] == 'falling')
            groups[split].append({'id': group_id, 'kind': 'fall' if label else 'adl',
                                  'source': clip['source'], 'truth_event': bool(label),
                                  'original_label': segment['label'], 'sampled_frames': len(times),
                                  'accepted_person_frames': int(values[:,55].sum())})
            for beginning, window in windows_for_segment(times, values, segment['start_s'], segment['end_s'], window_steps=STEPS):
                rows[split].append({'group': group_id, 'source': clip['source'], 'start_s': beginning,
                                    'label': label, 'feature': body_only(window), 'dataset': 'local_reviewed'})
    split_sources = {s: {g['source'] for g in values} for s,values in groups.items()}
    for s, sources in split_sources.items():
        for t, others in split_sources.items():
            if s != t and sources & others:
                raise ValueError(f'Source leakage between {s} and {t}')
    return rows, groups


def evaluate(model, rows, groups, threshold=.7):
    if not rows:
        return {'samples': 0}
    with torch.no_grad():
        probabilities = torch.cat([model(torch.from_numpy(np.stack([r['feature'] for r in rows[i:i+256]])).cuda()).softmax(1).cpu()
                                   for i in range(0, len(rows), 256)]).numpy()
    truth = np.array([r['label'] for r in rows])
    predictions = probabilities.argmax(1)
    result = metrics(truth, predictions, 2)
    output = [{**{k:v for k,v in row.items() if k != 'feature'}, 'prediction': int(pred),
               'fall_score': float(prob[1])} for row,pred,prob in zip(rows,predictions,probabilities)]
    events = []
    for group in groups:
        selected = [row for row in output if row['group'] == group['id']]
        maximum = max((r['fall_score'] for r in selected), default=None)
        events.append({**group, 'valid_windows': len(selected), 'max_uncalibrated_fall_score': maximum,
                       'event_detected': maximum is not None and maximum >= threshold,
                       'unknown_insufficient_pose': not selected})
    positive = [x for x in events if x['truth_event']]
    negative = [x for x in events if not x['truth_event']]
    result.update(samples=len(rows), window_predictions=output, sequence_events=events,
                  event_threshold=threshold, sequence_coverage=sum(not x['unknown_insufficient_pose'] for x in events)/len(events),
                  event_detection_rate=sum(x['event_detected'] for x in positive)/len(positive) if positive else None,
                  event_false_alarm_rate=sum(x['event_detected'] for x in negative)/len(negative) if negative else None,
                  positive_sequences=len(positive), negative_sequences=len(negative))
    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    rows, groups = build_arrays()
    for split in ['train', 'val', 'test']:
        if set(r['label'] for r in rows[split]) != {0,1}:
            raise ValueError(f'Missing class in {split}')
    train = rows['train']
    x = np.stack([r['feature'] for r in train])
    y = np.array([r['label'] for r in train])
    group_counts = Counter((r['group'],r['label']) for r in train)
    class_groups = {label: len({r['group'] for r in train if r['label']==label}) for label in [0,1]}
    weights = [1/group_counts[(r['group'],r['label'])]/class_groups[r['label']] for r in train]
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=64,
                        sampler=WeightedRandomSampler(weights, max(512,len(train)), replacement=True))
    model = ActionNet(2).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    best, best_score, best_epoch = None, -1, 0
    history = []
    for epoch in range(1,81):
        model.train()
        losses = []
        for features, labels in loader:
            features = body_only(augment_windows(features.numpy(), rng))
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(torch.from_numpy(features).cuda()), labels.cuda())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        validation = evaluate(model, rows['val'], groups['val'])
        history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)),
                        'val_macro_f1': validation['macro_f1'], 'val_accuracy': validation['accuracy']})
        if validation['macro_f1'] > best_score:
            best_score, best_epoch, best = validation['macro_f1'], epoch, copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch%5==0:
            print(json.dumps(history[-1]), flush=True)
        if epoch-best_epoch>=15:
            break
    model.load_state_dict(best)
    model.eval()
    torch.save({'task':'temporal_fall','state_dict':{k:v.cpu() for k,v in best.items()},'labels':LABELS,
                'sample_hz':10,'window':STEPS,'features':56,'feature_mode':'body_only',
                'pose_model':'yolo26n-pose.pt','pose_rect':False,'best_epoch':best_epoch,
                'purpose':'exploratory fall-event recognition; not a validated alarm',
                'event_definition':'A published UR Fall transition overlaps the trailing 1.5-second window. ADLs, including voluntary lying down, are negative.'}, OUTPUT/'action_baseline.pt')
    report = {'labels':LABELS,'best_epoch':best_epoch,'history':history,
              'window_counts':{s:dict(Counter(LABELS[r['label']] for r in v)) for s,v in rows.items()},
              'group_counts':{s:len(v) for s,v in groups.items()},
              'validation':evaluate(model,rows['val'],groups['val']),
              'heldout_urfall_test':evaluate(model,rows['test'],groups['test']),
              'local_diagnostic':evaluate(model,rows['local_diagnostic'],groups['local_diagnostic']),
              'limitations':['Sequence-disjoint splits; actor independence cannot be established from supplied metadata.',
                             'UR Fall test is a same-dataset held-out set, not ESP32 or fire-scene validation.',
                             'Published transition intervals are coarse; event definition includes transitions anywhere inside a trailing window.',
                             'Overlapping windows are correlated; sequence-level event counts and pose coverage must also be read.',
                             'Missing pose produces unknown; unknown positive sequences remain in the event detection denominator.',
                             'Local diagnostic videos were inspected during earlier development. Scores are not calibrated probabilities.']}
    (OUTPUT/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (OUTPUT/'training_manifest.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='feature'} for r in train],indent=2))
    np.savez_compressed(OUTPUT/'training_windows.npz',features=x,labels=y)
    print(json.dumps({k:v for k,v in report.items() if k not in ['validation','heldout_urfall_test','local_diagnostic','history']},ensure_ascii=False),flush=True)
    for split in ['validation','heldout_urfall_test','local_diagnostic']:
        print(split,json.dumps({k:v for k,v in report[split].items() if k not in ['window_predictions','sequence_events']},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
