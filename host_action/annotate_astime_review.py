"""Record visual review decisions; publisher stomachache is never a fine label."""
import hashlib
from pathlib import Path

from prepare_merged_actions import BASE, LYING, read, save, segment

ROOT = BASE / 'data/external/astime'
# Stratum-aware new rare-pose challenge, frozen before training. Every view and
# session of one actor has the same assignment. Original existing datasets keep
# their old splits. This is explicitly not ASTime's official evaluation protocol.
SPLITS = {'P002': 'train', 'P005': 'train', 'P006': 'train', 'P007': 'train',
          'P009': 'train', 'P010': 'test', 'P011': 'val', 'P015': 'test'}
FINE = {
    'P005_train_4-2': [(169., 176.)],
    'P005_train_5-1': [(363., 373.)],
    'P010_train_3-1': [(148., 154.)],
}


def main():
    plans = read(ROOT / 'video_download_plan.json') + read(ROOT / 'additional_video_plan.json')
    accepted = []
    for row in plans:
        path = ROOT / row['path']
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != row['lfs']['oid']:
            raise ValueError('Publisher hash mismatch')
        fine = FINE.get(path.stem, [])
        segments = []
        for event in row['intervals']:
            start, end = event['timestamp'] + 1., event['end_time'] - .5
            boundaries = sorted({start, end} | {v for pair in fine for v in pair if start < v < end})
            for left, right in zip(boundaries, boundaries[1:]):
                is_curled = any(a <= left and right <= b for a, b in fine)
                # Reclining versus seated is often ambiguous even in the source
                # labels. Keep the broad set rather than invent curled negatives.
                labels = 'curled_up' if is_curled else ['sitting'] + LYING
                basis = ('Visual review: sideways folded torso, bent knees and hands held at abdomen; '
                         'provisional, not independently double annotated' if is_curled else
                         'Visual review: reclined/sitting/lying state ambiguous; no fine posture inferred from stomachache')
                segments.append(segment(left, right, labels, basis=basis))
        actor = path.stem.split('_')[0]
        accepted.append({'source': str(path), 'sha256': digest, 'subject': actor,
            'split': SPLITS[actor], 'segments': segments,
            'evidence': str(ROOT / ('review_additional' if row in read(ROOT / 'additional_video_plan.json') else 'review') /
                            (path.stem + '.jpg'))})
    report = {'accepted': accepted, 'actor_splits': SPLITS,
        'fine_positive_definition': '蜷缩身体、手放腹部；不是卷腹运动，也不是泛化腹痛标签',
        'reviewer': 'Codex visual inspection of timestamped contact sheets; provisional',
        'fine_curled_intervals': FINE,
        'split_basis': 'New challenge: train P005, held-out test P010; other actors grouped by identity. No model results used.',
        'limitations': ['Only two visually clear curled actors, two training sessions and one test session.',
            'No independent curled validation actor; candidate selection uses other validation classes.',
            'A perfect one-segment curled test result would still provide very limited evidence.',
            'Other candidate states remain partial labels, not fine curled positives.',
            'No precise fall-event intervals added from transition timestamps without dense review.']}
    target = ROOT / 'reviewed_intervals_20261017.json'
    if target.exists() and read(target) != report:
        raise ValueError('Review manifest is frozen; create a new version for changes')
    save(target, report)
    print('FROZEN ASTIME', len(accepted), 'videos;', sum(len(v) for v in FINE.values()), 'fine curled intervals')


if __name__ == '__main__':
    main()
