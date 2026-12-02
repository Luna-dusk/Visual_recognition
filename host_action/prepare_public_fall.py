"""Extract frozen YOLO features from timestamped UR Fall camera-0 sequences."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from action_baseline import pose_features

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'data/external/urfall'
OUTPUT = BASE / 'data/prepared/urfall_pose_20261017'


def build_manifest():
    labels = defaultdict(dict)
    for name in ('falls', 'adls'):
        with (SOURCE / 'metadata' / f'urfall-cam0-{name}.csv').open() as stream:
            for row in csv.reader(stream):
                labels[row[0]][int(row[1])] = int(row[2])
    groups = defaultdict(list)
    for seq, frames in sorted(labels.items()):
        groups['fall' if seq.startswith('fall') else 'adl_lying' if 1 in frames.values() else 'adl_upright'].append(seq)
    rng = np.random.default_rng(42)
    splits = {}
    for kind, seqs in sorted(groups.items()):
        seqs = list(rng.permutation(seqs))
        n_val = 5 if kind == 'fall' else round(len(seqs) * .2)
        for index, seq in enumerate(seqs):
            splits[seq] = 'val' if index < n_val else 'test' if index < 2*n_val else 'train'
    archive_info = {x['name']: x for x in json.loads((SOURCE / 'download_manifest.json').read_text())['files']}
    clips = []
    for seq in sorted(labels):
        with (SOURCE / 'metadata' / f'{seq}-data.csv').open() as stream:
            times = {int(row[0]): float(row[1])/1000 for row in csv.reader(stream)}
        folder = SOURCE / 'extracted' / f'{seq}-cam0-rgb'
        files = sorted(folder.glob('*.png'), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
        selected, missing = [], []
        next_time = 0.
        for path in files:
            frame = int(path.stem.rsplit('-', 1)[1])
            if frame not in times:
                missing.append(frame)
                continue
            timestamp = times[frame]
            if timestamp + 1e-6 < next_time:
                continue
            while next_time <= timestamp + 1e-6:
                next_time += .1
            selected.append({'path': str(path), 'frame': frame, 'time_s': timestamp,
                             'posture_label': labels[seq].get(frame)})
        transition = [times[f] for f, lab in labels[seq].items() if lab == 0 and f in times]
        if seq.startswith('fall') and not transition:
            raise ValueError(f'No published transition labels: {seq}')
        clips.append({'id': seq, 'group': seq, 'split': splits[seq], 'source': str(folder),
                      'kind': 'fall' if seq.startswith('fall') else 'adl',
                      'actor_id': None, 'camera': 'cam0',
                      'raw_archive_sha256': archive_info[f'{seq}-cam0-rgb.zip']['sha256'],
                      'transition_interval_s': [min(transition), max(transition)] if transition else None,
                      'frames': selected, 'missing_timestamp_frames_excluded': missing})
    return clips


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    (OUTPUT / 'source_manifest.json').write_text(json.dumps(manifest, indent=2))
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model = YOLO(str(BASE / 'weights/yolo26n-pose.pt'))
    records = []
    for clip in manifest:
        target = OUTPUT / f"{clip['id']}.npz"
        if target.exists():
            with np.load(target) as data:
                valid = int(data['features'][:, 55].sum())
        else:
            values, counts, previous = [], [], None
            for start in range(0, len(clip['frames']), 24):
                frames = clip['frames'][start:start+24]
                images = [cv2.imread(v['path']) for v in frames]
                if any(im is None for im in images):
                    raise ValueError(f"Cannot decode {clip['id']}")
                results = model.predict(images, device=0, imgsz=640, conf=.25,
                                        rect=False, verbose=False)
                for result in results:
                    feature, previous = pose_features(result, previous)
                    values.append(feature)
                    counts.append(len(result.boxes))
            vectors = np.asarray(values, dtype=np.float32)
            np.savez_compressed(target, time_s=np.array([v['time_s'] for v in clip['frames']]),
                                frame_index=np.array([v['frame'] for v in clip['frames']]),
                                features=vectors, detected_people=np.array(counts))
            valid = int(vectors[:, 55].sum())
        record = {k:v for k,v in clip.items() if k != 'frames'}
        record.update(sampled_frames=len(clip['frames']), accepted_person_frames=valid)
        records.append(record)
        (OUTPUT / 'prepared.json').write_text(json.dumps(records, indent=2))
        print(json.dumps({k: record[k] for k in ('id', 'split', 'sampled_frames', 'accepted_person_frames')}), flush=True)


if __name__ == '__main__':
    main()
