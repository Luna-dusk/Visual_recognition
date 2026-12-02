"""RGB video + tracked RGB postures + optional per-track skeleton actions.

The RGB video model always runs independently of skeleton/detector success.
It was trained on scene clips: multi-person scene actions are NOT assigned to
individual people. Raw, confirmed and auxiliary outputs remain separate.
"""
import argparse
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from action_baseline import ActionNet, pose_features
from predict_merged_actions import crop_person, trailing_window
from prepare_merged_actions import BASE, read, OUT, compatible_video
from rgb_video_pipeline import frame_tensor, HZ, STEPS
from stream_action_state import RGBHistory, TrackHistory, DecisionFilter
from public_refinement import load_any_video_model as load_video_model
from http_mjpeg import LatestHTTPMJPEGCapture
from live_preview import LivePreview


def chosen_weights():
    for name in ['public_refinement_20261017', 'tsm_transfer_20261017', 'rgb_video_20261017']:
        summary = BASE / 'data/runs' / name / 'summary.json'
        if summary.exists():
            return Path(read(summary)['weights'])
    raise FileNotFoundError('RGB video training has not finished; wait for its summary.json')


def classify_posture(classifier, image, box, device, threshold):
    """No pose feature or keypoint confidence is involved in RGB classification."""
    box = np.asarray(box)
    if (box.shape != (4,) or not np.isfinite(box).all() or
            (box[2:] <= box[:2]).any() or (box[:2] >= image.shape[1::-1]).any() or (box[2:] <= 0).any()):
        return {'raw_label': None, 'uncalibrated_softmax': None, 'label': 'unknown_invalid_crop'}
    crop = crop_person(image, box)
    if not crop.size:
        return {'raw_label': None, 'uncalibrated_softmax': None, 'label': 'unknown_invalid_crop'}
    result = classifier.predict(crop, device=device, imgsz=224, verbose=False)[0]
    label = classifier.names[result.probs.top1]
    score = float(result.probs.top1conf)
    return {'raw_label': label, 'uncalibrated_softmax': score,
            'label': label if score >= threshold else 'unknown_low_confidence'}


def show_prediction(result, row, static_result=None):
    preview = (static_result if static_result is not None else result).plot()
    scale = max(1., 800 / preview.shape[1])
    if scale > 1:
        preview = cv2.resize(preview, None, fx=scale, fy=scale)
    scene = row['scene_action']
    lines = ['SCENE: ' + scene['label'],
             'RAW: ' + str(scene.get('raw_label')) + ' (score is uncalibrated)',
             f"People: {row['detected_people']} | ESC / Q: stop"]
    if static_result is not None:
        labels = [item['label'] for item in row['static_detections']]
        lines.append('YOLO STATIC: ' + (', '.join(labels) or 'no detection'))
    for index, line in enumerate(lines):
        cv2.putText(preview, line, (10, 25 + index * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 200, 255), 2)
    for person in ([] if static_result is not None else row['people']):
        x, y = (int(v * scale) for v in person['box'][:2])
        cv2.putText(preview, 'POSTURE: ' + person['posture']['label'], (max(0, x), max(100, y)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 200, 0), 1)
    cv2.imshow('Experimental tracked action recognition', preview)
    return cv2.waitKey(1) & 0xff in (27, ord('q'), ord('Q'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Local video or explicitly requested RGB camera URL')
    parser.add_argument('--video-weights', type=Path)
    parser.add_argument('--polar-weights', type=Path, help='Optional independent nine-class static YOLO detector')
    parser.add_argument('--rgb', type=Path, default=BASE / 'data/runs/merged_rgb_20261017/weights/best.pt')
    parser.add_argument('--temporal', type=Path, help='Optional local skeleton ActionNet checkpoint')
    parser.add_argument('--jsonl', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threshold', type=float, default=.7, help='Uncalibrated display threshold, not an acceptance threshold')
    parser.add_argument('--confirmations', type=int, default=2, help='Consecutive labels to display; 1 disables confirmation')
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--stream-timeout', type=float, default=5)
    parser.add_argument('--reconnect-stream', action='store_true', help='Retry a disconnected HTTP stream')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    font_dir = Path('/usr/share/fonts/truetype/msttcorefonts')
    if args.show and font_dir.is_dir():
        os.environ['QT_QPA_FONTDIR'] = str(font_dir)
    if not 0 <= args.threshold <= 1 or args.confirmations < 1:
        parser.error('Invalid decision policy')
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error('--max-seconds must be positive')
    if not np.isfinite(args.stream_timeout) or args.stream_timeout <= 0:
        parser.error('--stream-timeout must be positive and finite')
    if args.jsonl.exists():
        raise FileExistsError(args.jsonl)
    sys.path.insert(0, str(BASE / '.deps/tracking'))
    if importlib.util.find_spec('lap') is None:
        raise RuntimeError('Missing project tracking dependency lap; automatic installation is disabled')
    weights = args.video_weights or chosen_weights()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    print('Loading YOLO and video action models...', flush=True)
    video, checkpoint = load_video_model(weights, args.device)
    classifier = YOLO(str(args.rgb))
    detector = YOLO(str(BASE / 'weights/yolo26n-pose.pt'))
    static_detector = YOLO(str(args.polar_weights)) if args.polar_weights else None
    skeleton, skeleton_checkpoint = None, None
    if args.temporal:
        skeleton_checkpoint = torch.load(args.temporal, map_location='cpu', weights_only=True)
        if (skeleton_checkpoint['sample_hz'] != 10 or skeleton_checkpoint['pose_rect'] or
                skeleton_checkpoint['feature_mode'] != 'body_only'):
            raise ValueError('Unsupported skeleton checkpoint preprocessing')
        skeleton = ActionNet(len(skeleton_checkpoint['labels'])).to(args.device).eval()
        skeleton.load_state_dict(skeleton_checkpoint['state_dict'])
    remote = args.source.startswith(('http://', 'https://', 'rtsp://'))
    source = args.source
    if not remote and Path(source).suffix.lower() == '.avi' and (OUT / 'prepared.json').exists():
        original = str(Path(source).resolve())
        match = next((r for r in read(OUT / 'prepared.json')
                      if r['dataset'] == 'Weizmann' and r['source'] == original), None)
        if match:
            source = compatible_video(match)
    print('Opening source:', source, flush=True)
    if source.startswith(('http://', 'https://')):
        capture = LatestHTTPMJPEGCapture(source, timeout=args.stream_timeout, reconnect=args.reconnect_stream)
    elif remote:
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise ValueError('Cannot open source')
    fps = capture.get(cv2.CAP_PROP_FPS) if not remote else 0
    if not remote and (not np.isfinite(fps) or fps <= 0):
        capture.release()
        raise ValueError('Invalid local video FPS')
    history = RGBHistory(STEPS, HZ)
    scene_filter = DecisionFilter(args.threshold, args.confirmations)
    states = {}
    frame_index, next_sample, next_output, count = -1, 0., 0., 0
    started = capture.started if isinstance(capture, LatestHTTPMJPEGCapture) else time.monotonic()
    preview = LivePreview()
    next_status = 0.
    args.jsonl.parent.mkdir(parents=True, exist_ok=True)
    print('Experimental stream; scene video, per-track posture and optional skeleton are separate. '
          'Threshold/confirmation are uncalibrated; missing evidence is unknown.', flush=True)
    def infer():
        nonlocal frame_index, next_sample, next_output, count, next_status
        try:
            with args.jsonl.open('x') as output:
                output.write(json.dumps({'type': 'metadata', 'experimental': True,
                    'video_weights': str(weights), 'rgb_weights': str(args.rgb),
                    'polar_weights': str(args.polar_weights) if args.polar_weights else None,
                    'temporal_weights': str(args.temporal) if args.temporal else None,
                    'threshold': args.threshold, 'confirmations': args.confirmations,
                    'video_scope': 'scene', 'tracking': 'ByteTrack',
                    'acceptance_validated': False}, ensure_ascii=False) + '\n')
                while not preview.stop.is_set():
                    read_started = time.monotonic()
                    ok, image = capture.read()
                    read_ms = (time.monotonic() - read_started) * 1000
                    if not ok:
                        if remote:
                            raise RuntimeError('Camera stream stopped or timed out; prediction is unavailable')
                        break
                    frame_index += 1
                    timestamp = ((capture.last_timestamp - started) if isinstance(capture, LatestHTTPMJPEGCapture)
                                 else time.monotonic() - started) if remote else frame_index / fps
                    if args.max_seconds is not None and timestamp > args.max_seconds:
                        break
                    if timestamp + 1e-6 < next_sample:
                        continue
                    while next_sample <= timestamp + 1e-6:
                        next_sample += .1
                    inference_started = time.monotonic()
                    result = detector.track(image, persist=True, tracker='bytetrack.yaml', device=args.device,
                        imgsz=640, conf=.1, rect=False, verbose=False)[0]
                    identities = []
                    active = set()
                    for index in range(len(result.boxes)):
                        track_id = int(result.boxes.id[index]) if result.boxes.id is not None else None
                        # A detector box without a confirmed identity cannot be linked across frames.
                        identities.append(track_id if track_id is not None else 'untracked')
                        if track_id is None:
                            continue
                        active.add(track_id)
                        if track_id not in states:
                            states[track_id] = {'pose': TrackHistory(skeleton_checkpoint['window'] if skeleton else 20),
                                'posture_filter': DecisionFilter(args.threshold, args.confirmations)}
                        state = states[track_id]
                        state['last_seen'] = timestamp
                        pose = state['pose']
                        if pose.times and timestamp - pose.times[-1] > pose.max_gap:
                            state['posture_filter'].update()
                        pose.prepare(timestamp)
                        value, previous = pose_features(result[index:index + 1], pose.previous)
                        pose.append(timestamp, value, previous)
                    for track_id in list(states):
                        if track_id not in active:
                            states[track_id]['posture_filter'].update()
                        if timestamp - states[track_id]['last_seen'] > 2.:
                            del states[track_id]
                    history.append(timestamp, frame_tensor(image), identities)
                    if timestamp + 1e-6 < next_output:
                        continue
                    next_output = timestamp + .3
                    row = {'type': 'prediction', 'time_s': timestamp, 'detected_people': len(result.boxes),
                           'frames_received': getattr(capture, 'frame_count', frame_index + 1),
                           'receive_fps': capture.receive_fps() if isinstance(capture, LatestHTTPMJPEGCapture) else None,
                           'preview_fps': preview.fps if args.show and isinstance(capture, LatestHTTPMJPEGCapture) else None,
                           'read_ms': read_ms, 'history_samples': len(history.items),
                           'scene_action': {'label': 'unknown_insufficient_rgb_history', 'raw_label': None},
                           'people': []}
                    static_result = None
                    if static_detector is not None:
                        static_result = static_detector.predict(image, device=args.device,
                            imgsz=640, conf=.25, verbose=False)[0]
                        row['static_detections'] = [
                            {'label': static_detector.names[int(box.cls[0])],
                             'score': float(box.conf[0]), 'box': box.xyxy[0].cpu().tolist(),
                             'scope': 'static_posture_only'} for box in static_result.boxes]
                    window = history.window()
                    if window is not None:
                        values = torch.from_numpy(window['frames'].transpose(0, 3, 1, 2).copy())[None]
                        values = values.to(args.device).float() / 255.
                        context = torch.autocast('cuda', dtype=torch.float16) if str(args.device).startswith('cuda') else nullcontext()
                        with torch.inference_mode(), context:
                            probs = video(values).float().softmax(1)[0]
                        index = int(probs.argmax())
                        score, label = float(probs[index]), checkpoint['labels'][index]
                        row['scene_action'] = {'label': scene_filter.update(label, score), 'raw_label': label,
                            'uncalibrated_softmax': score, 'window_start_s': window['start_s'],
                            'window_end_s': window['end_s'], 'scope': 'scene',
                            'consistent_track_id': window['consistent_track_id']
                                if isinstance(window['consistent_track_id'], int) else None}
                    else:
                        scene_filter.update()
                    for index, track_id in enumerate(identities):
                        state = states.get(track_id)
                        posture = classify_posture(classifier, image, result.boxes.xyxy[index].cpu().numpy(),
                                                   args.device, args.threshold)
                        if state is not None:
                            posture['label'] = state['posture_filter'].update(posture['raw_label'], posture['uncalibrated_softmax'])
                        person = {'track_id': track_id if isinstance(track_id, int) else None,
                            'box': result.boxes.xyxy[index].cpu().tolist(), 'posture': posture,
                            'video_action': 'unknown_scene_level', 'skeleton_action': 'unknown_disabled'}
                        if window is not None and isinstance(track_id, int) and window['consistent_track_id'] == track_id:
                            # Association is allowed only when this one identity occupied every sampled frame.
                            person['video_action'] = row['scene_action']['label']
                        if skeleton is not None and state is not None:
                            pose = state['pose']
                            values = trailing_window(pose.times, pose.features, skeleton_checkpoint['window'])
                            person['skeleton_action'] = 'unknown_insufficient_pose'
                            if values is not None:
                                with torch.inference_mode():
                                    probs = skeleton(torch.from_numpy(values)[None].to(args.device)).softmax(1)[0]
                                label, score = skeleton_checkpoint['labels'][int(probs.argmax())], float(probs.max())
                                person['skeleton_action'] = label if score >= args.threshold else 'unknown_low_confidence'
                                person['skeleton_raw_label'], person['skeleton_uncalibrated_softmax'] = label, score
                        row['people'].append(person)
                    row['processing_ms'] = (time.monotonic() - inference_started) * 1000
                    row['published_monotonic'] = time.monotonic()
                    if remote:
                        preview.publish(row)
                    output.write(json.dumps(row, ensure_ascii=False) + '\n')
                    output.flush()
                    count += 1
                    if timestamp >= next_status:
                        scene = row['scene_action']
                        print(f"t={timestamp:.1f}s people={len(result.boxes)} "
                              f"action={scene['label']} raw={scene.get('raw_label')} "
                              f"score={scene.get('uncalibrated_softmax')} "
                              f"receive_fps={row['receive_fps']} preview_fps={row['preview_fps']} "
                              f"YOLO_STATIC={[d['label'] for d in row.get('static_detections', [])]}", flush=True)
                        next_status = timestamp + 1.
                    if args.show and not isinstance(capture, LatestHTTPMJPEGCapture) and show_prediction(result, row, static_result):
                        break
        finally:
            capture.release()
            if args.show and not isinstance(capture, LatestHTTPMJPEGCapture):
                cv2.destroyAllWindows()
        print('Saved', count, 'stream predictions:', args.jsonl, flush=True)

    if args.show and isinstance(capture, LatestHTTPMJPEGCapture):
        preview.run(infer, capture)
    else:
        infer()



if __name__ == '__main__':
    main()
