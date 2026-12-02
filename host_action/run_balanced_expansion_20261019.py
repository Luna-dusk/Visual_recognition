"""Continue frozen feature fusion with capped weak-data sampling.

Wait with standard-library modules only. Never train on validation/test data,
change rare-class labels, or use test predictions to choose another trial.
"""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
import datetime
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
RUN = BASE / 'data/runs/balanced_expansion_20261019'
DEPENDENCY = BASE / 'data/runs/public_refinement_20261017'
TRIALS = [
    {'name': f'linear_new{int(share*100)}_bal{int(power*100)}_seed{seed}',
     'head': 'linear', 'gamma': 0, 'seed': seed, 'epochs': 50, 'lr': .00005,
     'new_share': share, 'balance_power': power}
    for share, power, seed in [(.10, .5, 42), (.10, 1., 73), (.25, .5, 42), (.25, 1., 73)]
]


def balanced_weights(rows, old_ids, new_share, power):
    """Normalize old/new domains separately so weak additions have a fixed cap."""
    from collections import Counter
    if not 0 < new_share < 1 or not 0 <= power <= 1:
        raise ValueError('Invalid sampling policy')
    weights = [0.] * len(rows)
    for is_new, mass in [(False, 1-new_share), (True, new_share)]:
        selected = [(i,r) for i,r in enumerate(rows) if (r['id'] not in old_ids) == is_new]
        if not selected:
            raise ValueError('Old/new training domain is empty')
        counts = Counter((tuple(r['allowed_labels']),r['dataset'],r['group']) for _,r in selected)
        groups = Counter((labels,dataset) for labels,dataset,group in counts)
        datasets = Counter(labels for labels,dataset in groups)
        raw=[]
        for i,r in selected:
            labels=tuple(r['allowed_labels'])
            denominator=counts[(labels,r['dataset'],r['group'])]*groups[(labels,r['dataset'])]*datasets[labels]
            raw.append((i,(.3 if len(labels)>1 else 1.)/denominator**power))
        total=sum(value for _,value in raw)
        for i,value in raw:
            weights[i]=mass*value/total
    return weights


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def wait_for_tsm():
    if not (DEPENDENCY / 'summary.json').exists():
        raise RuntimeError('Previous fusion experiment must be complete')


def target_shortfalls(report, policy):
    reasons = []
    accuracy = report['target_accuracy_including_unknown']
    if accuracy is None or not math.isfinite(accuracy) or accuracy < policy['overall_accuracy_min']:
        reasons.append({'metric': 'overall_accuracy', 'actual': accuracy, 'required': policy['overall_accuracy_min']})
    for label in policy['targets']:
        value = report['per_class'][label]
        if (value['support'] <= 0 or value['recall'] is None or not math.isfinite(value['recall']) or
                value['recall'] < policy['per_target_recall_min']):
            reasons.append({'metric': 'recall', 'label': label, 'actual': value['recall'],
                            'support': value['support'], 'required': policy['per_target_recall_min']})
    return reasons


def validation_key(report, policy):
    """Prioritize supported validation constraints, then the weakest metric.

    A missing validation class cannot be validated by this key; final acceptance
    separately requires every target. No test labels/predictions enter ranking.
    """
    accuracy = report['target_accuracy_including_unknown']
    recalls = [report['per_class'][label]['recall'] for label in policy['targets']
               if report['per_class'][label]['support'] > 0]
    if accuracy is None or not math.isfinite(accuracy) or not recalls or any(
            value is None or not math.isfinite(value) for value in recalls):
        return (0, -1., -1.)
    ratios = [accuracy / policy['overall_accuracy_min']] + [value / policy['per_target_recall_min'] for value in recalls]
    return (int(min(ratios) >= 1.), min(ratios), .5 * accuracy + .5 * sum(recalls) / len(recalls))


def train(data_dir=None, reuse_dir=None, extra_inventory=None):
    import random
    from collections import Counter, defaultdict
    import cv2
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    import rgb_video_pipeline as rgb
    from public_refinement import ARCHITECTURE, FEATURES, FrozenEncoders, build_head

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    previous = read(DEPENDENCY / 'summary.json')
    policy = read(BASE / 'data/runs/acceptance_20261017.json')
    previous_test = read(DEPENDENCY / 'test_metrics.json')
    original_segments = read(BASE / 'data/prepared/rgb_video_20261017/segments.json')
    original_rows = [{**window, 'id': seg['id'], 'allowed_labels': seg['allowed_labels'],
                     'dataset': seg['dataset'], 'group': seg['group'], 'split': seg['split']}
                    for seg in original_segments for window in seg['windows']]
    old_ids = {seg['id'] for seg in original_segments}
    rgb.OUT = Path(data_dir) if data_dir else BASE / 'data/prepared/overnight_expansion_20261018'
    segments = read(rgb.OUT / 'segments.json')
    if [s for s in segments if s['split'] != 'train'] != [s for s in original_segments if s['split'] != 'train']:
        raise ValueError('Frozen validation/test segments changed')
    if {row['id'] for row in previous_test['segment_predictions']} != {
            row['id'] for row in segments if row['split'] == 'test'}:
        raise ValueError('Frozen test segments differ from the preceding experiment')
    readiness = {}
    for split in ['train', 'val', 'test']:
        readiness[split] = {}
        for label in policy['targets']:
            selected = [seg for seg in segments if seg['split'] == split and seg['allowed_labels'] == [label]]
            readiness[split][label] = {'segments': len(selected), 'groups': len({seg['group'] for seg in selected}),
                'without_rgb_windows': sum(not seg['windows'] for seg in selected),
                'max_recall_given_current_decoding': (sum(bool(seg['windows']) for seg in selected) / len(selected)
                                                    if selected else None)}
    save(RUN / 'data_readiness.json', readiness)
    references = read(DEPENDENCY / 'plan.json')['inventory']['encoders']
    baseline_checkpoint = torch.load(previous['weights'], map_location='cpu', weights_only=True)
    if baseline_checkpoint['head_kind'] != 'linear' or baseline_checkpoint['encoders'] != references:
        raise ValueError('Warm-start architecture or encoder mismatch')
    splits = {split: [seg for seg in segments if seg['split'] == split] for split in ['train', 'val', 'test']}
    rows = [{**window, 'id': seg['id'], 'allowed_labels': seg['allowed_labels'],
             'dataset': seg['dataset'], 'group': seg['group'], 'split': seg['split']}
            for seg in segments for window in seg['windows']]
    if rows[:len(original_rows)] != original_rows:
        raise ValueError('Cached original window ordering changed')
    if not rows or not all(splits.values()):
        raise ValueError('Missing frozen data split')
    inventory = {'segments_sha256': digest(rgb.OUT / 'segments.json'), 'encoders': references,
                 'code_sha256': {name: digest(BASE / name) for name in
                                 ['run_balanced_expansion_20261019.py', 'public_refinement.py', 'rgb_video_pipeline.py', 'tsm_video.py']},
                 'test_manifest_sha256': read(rgb.OUT / 'audit.json')['test_manifest_sha256'],
                 'reused_features_sha256': digest(DEPENDENCY / 'features.npy'),
                 'baseline_weights_sha256': digest(Path(previous['weights']))}
    reusable_rows = original_rows
    reusable_features = DEPENDENCY / 'features.npy'
    if reuse_dir is not None:
        reuse_dir = Path(reuse_dir)
        # The supplied cache must prove its exact input-segment prefix and
        # identical encoder weights. Never attach a cache by shape alone.
        reuse_plan = read(reuse_dir / 'plan.json')
        previous_segments = read(BASE / 'data/prepared/overnight_expansion_20261018/segments.json')
        if (reuse_plan['inventory']['segments_sha256'] != digest(BASE / 'data/prepared/overnight_expansion_20261018/segments.json')
                or reuse_plan['inventory']['encoders'] != references):
            raise ValueError('Reusable cache input or encoder mismatch')
        reusable_rows = [{**window, 'id': seg['id'], 'allowed_labels': seg['allowed_labels'],
                          'dataset': seg['dataset'], 'group': seg['group'], 'split': seg['split']}
                         for seg in previous_segments for window in seg['windows']]
        if rows[:len(reusable_rows)] != reusable_rows:
            raise ValueError('Reusable feature prefix differs from new data')
        reusable_features = reuse_dir / 'features.npy'
        inventory['prefix_features_sha256'] = digest(reusable_features)
        inventory['prefix_feature_rows'] = len(reusable_rows)
    if extra_inventory is not None:
        inventory['additional_inputs'] = extra_inventory
    plan = {'trials': TRIALS, 'inventory': inventory, 'acceptance': policy,
            'selection': 'Four prespecified warm-start candidates plus previous fusion model; supported validation constraints and weakest metric; final test once',
            'loss': 'Partial-label loss with 10%/25% new weak-data sampling mass and two source/group balance strengths',
            'warm_start': previous['weights'], 'old_feature_rows_reused': len(reusable_rows),
            'limits': previous['limitations'] + [
                'Frozen encoders previously fitted training data; cached validation/test embeddings are not used for gradients.',
                'No independent curled-up validation actor; target generalization remains unverified.',
                'Finite search is not a guarantee of reaching thresholds. Exhaustion emits unmet targets instead of reusing test errors.']}
    if (RUN / 'plan.json').exists() and read(RUN / 'plan.json') != plan:
        raise RuntimeError('Refinement plan/input changed; retain this run and use a new directory')
    save(RUN / 'plan.json', plan)
    save(RUN / 'status.json', {'stage': 'extracting_frozen_video_features', 'pid': os.getpid()})
    cache_path = RUN / 'features.npy'
    if not cache_path.exists():
        encoders = FrozenEncoders(references).cuda().eval()
        temporary = RUN / 'features.tmp.npy'
        features = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float16, shape=(len(rows), FEATURES))
        prior_features = np.load(reusable_features, mmap_mode='r')
        if prior_features.shape != (len(reusable_rows), FEATURES):
            raise ValueError('Original feature cache shape mismatch')
        features[:len(reusable_rows)] = prior_features
        del prior_features
        loader = DataLoader(rgb.WindowDataset(rows[len(reusable_rows):]), batch_size=2, shuffle=False, num_workers=0)
        position = len(reusable_rows)
        print('REUSED FUSION FEATURES', position, '/', len(rows), flush=True)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            for values, _ in loader:
                value = encoders(values.cuda()).float().cpu().numpy()
                if not np.isfinite(value).all():
                    raise ValueError('Nonfinite encoder features')
                features[position:position + len(value)] = value
                position += len(value)
                if position % 100 == 0 or position == len(rows):
                    save(RUN / 'status.json', {'stage': 'extracting_frozen_video_features',
                         'processed': position, 'expected': len(rows), 'pid': os.getpid()})
                    print('REFINEMENT FEATURES', position, '/', len(rows), flush=True)
        features.flush()
        del features, encoders
        temporary.replace(cache_path)
        torch.cuda.empty_cache()
    features = np.load(cache_path, mmap_mode='r')
    if features.shape != (len(rows), FEATURES):
        raise ValueError('Feature inventory differs from frozen plan')
    mask_values = np.zeros((len(rows), len(rgb.LABELS)), bool)
    for index, row in enumerate(rows):
        mask_values[index, [rgb.LABELS.index(label) for label in row['allowed_labels']]] = True
    train_indices = [i for i, row in enumerate(rows) if row['split'] == 'train']
    if not train_indices:
        raise ValueError('No readable training windows')
    training_rows = [rows[i] for i in train_indices]
    counts = Counter((tuple(r['allowed_labels']), r['dataset'], r['group']) for r in training_rows)
    groups = Counter((labels, dataset) for labels, dataset, group in counts)
    datasets = Counter(labels for labels, dataset in groups)
    weights = [(.3 if len(r['allowed_labels']) > 1 else 1.) /
               (counts[(tuple(r['allowed_labels']), r['dataset'], r['group'])] *
                groups[(tuple(r['allowed_labels']), r['dataset'])] * datasets[tuple(r['allowed_labels'])])
               for r in training_rows]

    class Features(Dataset):
        def __init__(self, indices):
            self.indices = indices

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, index):
            index = self.indices[index]
            return torch.from_numpy(np.array(features[index], dtype=np.float32)), torch.from_numpy(mask_values[index])

    def evaluate(head, split):
        indices = [i for i, row in enumerate(rows) if row['split'] == split]
        loader = DataLoader(Features(indices), batch_size=128, shuffle=False, num_workers=0)
        probabilities, position = defaultdict(list), 0
        head.eval()
        with torch.inference_mode():
            for values, _ in loader:
                probs = head(values.cuda()).softmax(1).cpu().numpy()
                if not np.isfinite(probs).all():
                    raise ValueError('Nonfinite refined predictions')
                for index, probability in zip(indices[position:position + len(values)], probs):
                    probabilities[rows[index]['id']].append(probability)
                position += len(values)
        return rgb.metrics(splits[split], probabilities)

    def checkpoint_save(path, value):
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save(value, temporary)
        temporary.replace(path)

    candidates = []
    for trial in TRIALS:
        folder = RUN / trial['name']
        folder.mkdir(exist_ok=True)
        if (folder / 'validation.json').exists():
            report = read(folder / 'validation.json')
            candidates.append({'name': trial['name'], 'score': rgb.selection_score(report),
                               'selection_key': validation_key(report, policy),
                               'weights': str(folder / 'best.pt'), 'family': 'feature_refinement'})
            continue
        save(RUN / 'status.json', {'stage': 'training_refinement', 'trial': trial['name'], 'pid': os.getpid()})
        torch.manual_seed(trial['seed'])
        np.random.seed(trial['seed'])
        random.seed(trial['seed'])
        head = build_head(trial['head']).cuda()
        head.load_state_dict(baseline_checkpoint['head_state_dict'])
        weights = balanced_weights(training_rows, old_ids, trial['new_share'], trial['balance_power'])
        optimizer = torch.optim.AdamW(head.parameters(), lr=trial['lr'], weight_decay=.02)
        best_score, best_key, best_epoch, history, first_epoch = -1., (-1, -1., -1.), 0, [], 1
        resume_path = folder / 'resume.pt'
        if resume_path.exists():
            resume = torch.load(resume_path, map_location='cpu', weights_only=True)
            head.load_state_dict(resume['head'])
            optimizer.load_state_dict(resume['optimizer'])
            best_score, best_epoch, history = resume['best_score'], resume['best_epoch'], resume['history']
            best_key = tuple(resume['best_key'])
            first_epoch = resume['epoch'] + 1
            del resume
        for epoch in range(first_epoch, trial['epochs'] + 1):
            if history and history[-1]['epoch'] - best_epoch >= 6:
                break
            seed = trial['seed'] + epoch
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            sampler = WeightedRandomSampler(weights, min(max(4096, len(training_rows)), 12000),
                replacement=True, generator=torch.Generator().manual_seed(seed))
            loader = DataLoader(Features(train_indices), batch_size=128, sampler=sampler, num_workers=0)
            head.train()
            losses = []
            for values, masks in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = head(values.cuda())
                partial_loss = torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~masks.cuda(), -torch.inf), 1)
                loss = ((1 - torch.exp(-partial_loss)).pow(trial['gamma']) * partial_loss).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite refinement loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.)
                optimizer.step()
                losses.append(float(loss.detach()))
            validation = evaluate(head, 'val')
            score = rgb.selection_score(validation)
            key = validation_key(validation, policy)
            record = {'epoch': epoch, 'loss': float(np.mean(losses)), 'validation_score': score,
                      'validation_selection_key': key,
                      'validation_target_accuracy': validation['target_accuracy_including_unknown']}
            history.append(record)
            print(trial['name'], json.dumps(record), flush=True)
            if key > best_key:
                best_score, best_key, best_epoch = score, key, epoch
                checkpoint_save(folder / 'best.pt', {'architecture': ARCHITECTURE,
                    'head_kind': trial['head'], 'head_state_dict': {k: v.detach().cpu() for k, v in head.state_dict().items()},
                    'encoders': references, 'labels': rgb.LABELS, 'steps': rgb.STEPS,
                    'sample_hz': rgb.HZ, 'size': rgb.SIZE, 'best_epoch': best_epoch, 'inventory': inventory})
                save(folder / 'best_validation.json', validation)
            save(folder / 'history.json', history)
            checkpoint_save(resume_path, {'head': head.state_dict(), 'optimizer': optimizer.state_dict(),
                'best_key': best_key,
                'best_score': best_score, 'best_epoch': best_epoch, 'history': history, 'epoch': epoch})
        report = read(folder / 'best_validation.json')
        save(folder / 'validation.json', report)
        save(folder / 'validation_errors_for_review.json',
             [row for row in report['segment_predictions'] if not row['correct']])
        candidates.append({'name': trial['name'], 'score': rgb.selection_score(report),
                           'selection_key': validation_key(report, policy),
                           'weights': str(folder / 'best.pt'), 'family': 'feature_refinement'})
        del head, optimizer
        torch.cuda.empty_cache()
    previous_validation = read(Path(previous['weights']).parent / 'validation.json')
    if {row['id'] for row in previous_validation['segment_predictions']} != {row['id'] for row in splits['val']}:
        raise ValueError('Previous validation segments differ from refinement validation')
    candidates.append({**previous['selected'], 'family': 'previous_best',
                       'selection_key': validation_key(previous_validation, policy)})
    selected = max(candidates, key=lambda row: tuple(row['selection_key']))
    save(RUN / 'selection.json', {'candidates': candidates, 'selected': selected})
    if selected['family'] == 'feature_refinement':
        checkpoint = torch.load(selected['weights'], map_location='cpu', weights_only=True)
        head = build_head(checkpoint['head_kind']).cuda()
        head.load_state_dict(checkpoint['head_state_dict'])
        test = evaluate(head, 'test')
    else:
        test = previous_test
    shortfalls = target_shortfalls(test, policy)
    save(RUN / 'test_metrics.json', test)
    summary = {'selected': selected, 'weights': selected['weights'], 'candidates': candidates,
        'acceptance': policy, 'test_target_accuracy_including_unknown': test['target_accuracy_including_unknown'],
        'target_recalls': {label: test['per_class'][label] for label in policy['targets']},
        'public_thresholds_passed': not shortfalls, 'deployment_acceptance_passed': False,
        'remaining_shortfalls': shortfalls, 'limitations': plan['limits']}
    save(RUN / 'summary.json', summary)
    save(RUN / 'status.json', {'stage': 'public_thresholds_met' if not shortfalls else 'search_finished_targets_unmet',
                             'remaining_shortfalls': shortfalls, 'pid': os.getpid()})
    print('PUBLIC REFINEMENT FINISHED', json.dumps(summary), flush=True)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'worker.lock').open('a') as singleton:
        try:
            fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Refinement worker is already running')
        if (RUN / 'summary.json').exists():
            print('Completed run retained', RUN, flush=True)
            return
        try:
            names = ['run_balanced_expansion_20261019.py', 'public_refinement.py', 'rgb_video_pipeline.py', 'tsm_video.py']
            code = {name: digest(BASE / name) for name in names}
            save(RUN / 'queue.json', {'pid': os.getpid(), 'trials': TRIALS, 'code_sha256': code,
                'acceptance': read(BASE / 'data/runs/acceptance_20261017.json'),
                'wait_for': str(DEPENDENCY / 'summary.json')})
            save(RUN / 'status.json', {'stage': 'waiting_for_gpu', 'pid': os.getpid()})
            print('PUBLIC REFINEMENT QUEUED; no GPU or neural libraries allocated while waiting', flush=True)
            wait_for_tsm()
            if any(digest(BASE / name) != value for name, value in code.items()):
                raise RuntimeError('Code changed while queued; review and restart')
            with (BASE / 'data/runs/gpu_training.lock').open('a') as gpu:
                fcntl.flock(gpu, fcntl.LOCK_EX)
                train()
            save(RUN / 'completion.json', {'finished': datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                'summary': str(RUN / 'summary.json'), 'target_met': read(RUN / 'summary.json')['public_thresholds_passed']})
        except Exception as error:
            failure = {'stage': 'failed', 'type': type(error).__name__, 'message': str(error), 'pid': os.getpid()}
            save(RUN / 'failure.json', failure)
            save(RUN / 'status.json', failure)
            raise


if __name__ == '__main__':
    main()
