#!/usr/bin/env python3
"""Record ESP32 RGB/thermal data, replay RGB, and label time intervals."""

import argparse
from bisect import bisect_left
from datetime import datetime, timezone
from email.message import Message
import http.client
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

ACTIONS = ('standing_still', 'running', 'falling', 'prone_still',
           'squatting', 'squatting_cycle', 'curled_up', 'crunch',
           'walking', 'sitting', 'bending', 'other', 'no_person', 'unknown')
PRESENCE = ('present', 'absent', 'unknown')
NETWORK_ERRORS = (OSError, EOFError, ValueError, http.client.HTTPException)


def dump(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def emit(handle, data):
    handle.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
    handle.flush()


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('需要大于 0 的有限数值')
    return number


def identifier(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value):
        raise argparse.ArgumentTypeError('只使用 1~64 位英文字母、数字、下划线或连字符')
    return value


def board_address(value):
    url = urlsplit(value)
    if (url.scheme != 'http' or not url.hostname or url.username is not None
            or url.password is not None or url.path not in ('', '/')
            or url.query or url.fragment):
        raise ValueError('请使用 http://板子IP 或 http://板子IP:80')
    return url.hostname, url.port or 80


def get_json(host, port, path, timeout):
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        connection.request('GET', path)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f'{path}: HTTP {response.status}')
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError('JSON 响应超过 64 KiB')
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError('预期 JSON 对象')
        return result
    finally:
        connection.close()


def boundary_from(content_type):
    message = Message()
    message['content-type'] = content_type or ''
    value = message.get_param('boundary', header='content-type')
    if message.get_content_type() != 'multipart/x-mixed-replace' or not value:
        raise ValueError('预期 MJPEG multipart 响应')
    boundary = value.encode('ascii')
    if len(boundary) > 200 or b'\r' in boundary or b'\n' in boundary:
        raise ValueError('非法 multipart 边界')
    return b'--' + boundary


def read_jpeg(stream, boundary):
    """Bounded multipart reader, matching the existing camera benchmark protocol."""
    used = 0
    while True:
        line = stream.readline(4097)
        used += len(line)
        if not line:
            raise EOFError('视频流已结束')
        if used > 4096:
            raise ValueError('multipart 头部过大')
        if line.strip() == boundary:
            break
        if line.strip():
            raise ValueError('非法 multipart 边界或视频流已关闭')
    headers = {}
    while True:
        line = stream.readline(4097)
        used += len(line)
        if not line or used > 4096:
            raise ValueError('multipart 头部不完整或过大')
        if line in (b'\r\n', b'\n'):
            break
        key, separator, value = line.partition(b':')
        key = key.strip().lower()
        if not separator or key in headers:
            raise ValueError('非法或重复 multipart 头部')
        headers[key] = value.strip()
    try:
        size = int(headers[b'content-length'])
    except (KeyError, ValueError) as exc:
        raise ValueError('缺少合法 Content-Length') from exc
    if not 4 <= size <= 1024 * 1024 or headers.get(b'content-type', b'').lower() != b'image/jpeg':
        raise ValueError('非法 JPEG 类型或大小')
    chunks = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError('JPEG 数据被截断')
        chunks.append(chunk)
        remaining -= len(chunk)
    data = b''.join(chunks)
    if not data.startswith(b'\xff\xd8') or not data.endswith(b'\xff\xd9'):
        raise ValueError('JPEG 起止标记不完整')
    return data


def validate_thermal(data):
    if data.get('width') != 32 or data.get('height') != 24:
        raise ValueError('热成像尺寸不是 32×24')
    pixels = data.get('temperatures')
    if not isinstance(pixels, list) or len(pixels) != 768:
        raise ValueError('热成像需要 768 个温度值')
    values = pixels + [data.get('sensor_temperature'), data.get('age_ms')]
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError('热成像包含非有限数值或缺少元数据')
    if data['age_ms'] < 0 or type(data.get('sequence')) is not int or data['sequence'] < 0:
        raise ValueError('非法热成像帧序号或年龄')


def thermal_worker(host, port, clip, started, args, stop, summary):
    previous = None
    with (clip / 'thermal.jsonl').open('w', encoding='utf-8') as frames, \
            (clip / 'thermal_errors.jsonl').open('w', encoding='utf-8') as errors:
        while not stop.is_set():
            requested = time.monotonic()
            try:
                data = get_json(host, port, '/thermal/frame', args.timeout)
                received = time.monotonic()
                validate_thermal(data)
                if data['sequence'] != previous:
                    emit(frames, {'request_s': requested - started,
                                  'received_s': received - started,
                                  'received_unix_ns': time.time_ns(), 'frame': data})
                    summary['frames'] += 1
                    if previous is not None and data['sequence'] < previous:
                        emit(errors, {'t_s': received - started, 'error': 'sequence 回退，可能重启'})
                        summary['sequence_resets'] += 1
                    previous = data['sequence']
                else:
                    summary['duplicate_responses'] += 1
            except NETWORK_ERRORS as exc:
                summary['errors'] += 1
                emit(errors, {'t_s': time.monotonic() - started, 'error': str(exc)})
            stop.wait(max(0, 1 / args.thermal_hz - (time.monotonic() - requested)))


def run_thermal(*arguments):
    summary = arguments[-1]
    try:
        thermal_worker(*arguments)
    except Exception as exc:
        summary['fatal_error'] = f'{type(exc).__name__}: {exc}'
        summary['errors'] += 1


def record(args):
    host, port = board_address(args.board)
    clip_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid4().hex[:8]
    clip = args.output.resolve() / args.subject / args.session / clip_id
    (clip / 'rgb').mkdir(parents=True, exist_ok=False)
    metadata = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'board': args.board, 'stream_port': args.stream_port,
                'subject': args.subject, 'session': args.session, 'scene': args.scene,
                'distance_m': args.distance_m, 'intended_action': args.action,
                'requested_seconds': args.seconds, 'thermal_enabled': not args.no_thermal,
                'timing': 'Host receive times only; RGB and thermal are not hardware synchronized.',
                'status': 'recording'}
    dump(clip / 'metadata.json', metadata)
    dump(clip / 'annotations.json', {'schema_version': 1, 'reviewed': False, 'segments': []})
    started = time.monotonic()
    stop = threading.Event()
    summary = {'frames': 0, 'errors': 0, 'duplicate_responses': 0, 'sequence_resets': 0}
    thread = None
    connection = http.client.HTTPConnection(host, args.stream_port, timeout=args.timeout)
    count = 0
    first = last = None
    error = None
    print(f'保存目录：{clip}\n请暂停浏览器视频；本程序占用一个 RGB 流连接。', flush=True)
    try:
        if not args.no_thermal:
            thread = threading.Thread(target=run_thermal,
                                      args=(host, port, clip, started, args, stop, summary))
            thread.start()
        connection.request('GET', '/stream')
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f'RGB HTTP {response.status}')
        boundary = boundary_from(response.getheader('Content-Type'))
        progress = started
        with (clip / 'rgb.jsonl').open('w', encoding='utf-8') as index:
            while time.monotonic() - started < args.seconds:
                jpeg = read_jpeg(response, boundary)
                now = time.monotonic()
                unix_ns = time.time_ns()
                relative = f'rgb/{count:06d}.jpg'
                (clip / relative).write_bytes(jpeg)
                emit(index, {'index': count, 'file': relative,
                             'received_s': now - started, 'received_unix_ns': unix_ns,
                             'bytes': len(jpeg)})
                first = now if first is None else first
                last = now
                count += 1
                if now - progress >= 2:
                    print(f'{now - started:.1f}s：RGB {count} 帧，热成像 {summary["frames"]} 帧', flush=True)
                    progress = now
        metadata['status'] = 'complete'
    except KeyboardInterrupt:
        metadata['status'] = 'interrupted'
    except NETWORK_ERRORS as exc:
        error = str(exc)
        metadata['status'] = 'failed'
    finally:
        stop.set()
        connection.close()
        if thread is not None:
            thread.join()
        elapsed = time.monotonic() - started
        metadata.update({'elapsed_s': elapsed, 'rgb_frames': count, 'thermal': summary,
                         'first_rgb_s': None if first is None else first - started,
                         'last_rgb_s': None if last is None else last - started,
                         'rgb_receive_fps': (count - 1) / (last - first)
                         if count > 1 and last > first else None,
                         'error': error})
        metadata['paired_data_available'] = count > 0 and summary['frames'] > 0
        dump(clip / 'metadata.json', metadata)
    print(f'RGB {count} 帧；热成像 {summary["frames"]} 帧、错误 {summary["errors"]} 次。')
    if error:
        print(error, file=sys.stderr)
    if not args.no_thermal and (not summary['frames'] or summary['errors'] or summary['sequence_resets']):
        print('热成像数据需要复核：请查看 metadata.json 和 thermal_errors.jsonl。', file=sys.stderr)
    return 1 if error or not count or summary.get('fatal_error') or (not args.no_thermal and not summary['frames']) else 0


def load_frames(clip):
    rows = [json.loads(line) for line in (clip / 'rgb.jsonl').read_text(encoding='utf-8').splitlines()]
    if not rows:
        raise ValueError('没有 RGB 帧')
    return rows


def label(args):
    rows = load_frames(args.clip)
    if not (math.isfinite(args.start) and math.isfinite(args.end)
            and 0 <= args.start < args.end <= rows[-1]['received_s']):
        raise ValueError(f'时间必须满足 0 <= start < end <= {rows[-1]["received_s"]:.3f}')
    if args.action not in ('no_person', 'unknown') and args.rgb_presence == 'absent':
        raise ValueError('RGB 无人时不能标注人体动作')
    if args.action == 'no_person' and args.rgb_presence != 'absent':
        raise ValueError('no_person 需要 --rgb-presence absent')
    path = args.clip / 'annotations.json'
    annotation = json.loads(path.read_text(encoding='utf-8'))
    if any(args.start < item['end_s'] and args.end > item['start_s']
           for item in annotation['segments']):
        raise ValueError('时间段与已有标注重叠；请先复核 annotations.json')
    annotation['segments'].append({'start_s': args.start, 'end_s': args.end,
                                   'action': args.action, 'rgb_presence': args.rgb_presence,
                                   'thermal_presence': args.thermal_presence, 'note': args.note})
    annotation['segments'].sort(key=lambda item: item['start_s'])
    # Each submitted interval is reviewed; gaps remain unlabelled, never auto-filled.
    annotation['reviewed'] = True
    dump(path, annotation)
    print(f'已保存：{path}；未标注时间段仍然留空。')
    return 0


def play(args):
    import cv2
    import numpy as np
    rows = load_frames(args.clip)
    thermal_rows = []
    if args.thermal:
        thermal_rows = [json.loads(line) for line in
                        (args.clip / 'thermal.jsonl').read_text(encoding='utf-8').splitlines()]
    thermal_times = [row['received_s'] for row in thermal_rows]
    index = 0
    paused = False
    print('空格暂停/播放，a/d 逐帧并暂停，q 退出；屏幕 t 为标注用的接收时间。')
    try:
        while True:
            row = rows[index]
            image = cv2.imread(str(args.clip / row['file']))
            if image is None:
                raise ValueError(f'无法解码 {row["file"]}')
            image = cv2.resize(image, (640, 480))
            cv2.putText(image, f't={row["received_s"]:.3f}s frame={index} {"PAUSED" if paused else "PLAY"}',
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 0), 1)
            if args.thermal:
                panel = np.zeros((480, 640, 3), dtype=np.uint8)
                position = bisect_left(thermal_times, row['received_s'])
                nearby = thermal_rows[max(0, position - 1):position + 1]
                nearest = min(nearby, key=lambda item: abs(item['received_s'] - row['received_s'])) if nearby else None
                if nearest and abs(nearest['received_s'] - row['received_s']) <= .5:
                    frame = nearest['frame']
                    values = np.array(frame['temperatures'], dtype=np.float32).reshape(24, 32)
                    low, high = float(values.min()), float(values.max())
                    scaled = np.uint8(np.clip((values - low) / max(high - low, .01) * 255, 0, 255))
                    panel = cv2.resize(cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO),
                                       (640, 480), interpolation=cv2.INTER_NEAREST)
                    delta_rx = nearest['received_s'] - row['received_s']
                    caption = f'{low:.1f}..{high:.1f} C  dt_rx={delta_rx:+.3f}s age={frame["age_ms"]}ms'
                else:
                    caption = 'No thermal frame within 0.5s of RGB receive time'
                cv2.putText(panel, caption, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
                cv2.putText(panel, 'Approximate receive-time pairing; NOT synchronized', (8, 460),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
                image = np.concatenate((image, panel), axis=1)
            cv2.imshow('RGB review', image)
            delta = rows[index + 1]['received_s'] - row['received_s'] if index + 1 < len(rows) else .1
            key = cv2.waitKey(30 if paused else max(1, min(2000, round(delta * 1000)))) & 0xff
            if key == ord('q') or cv2.getWindowProperty('RGB review', cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(' '):
                paused = not paused
            elif key in (ord('a'), ord('d')):
                index = max(0, min(len(rows) - 1, index + (1 if key == ord('d') else -1)))
                paused = True
            elif not paused:
                if index + 1 < len(rows):
                    index += 1
                else:
                    paused = True
    finally:
        cv2.destroyAllWindows()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    collect = commands.add_parser('record', help='采集原始 RGB 和热成像')
    collect.add_argument('--board', required=True)
    collect.add_argument('--subject', required=True, type=identifier)
    collect.add_argument('--session', required=True, type=identifier)
    collect.add_argument('--action', required=True, choices=ACTIONS)
    collect.add_argument('--seconds', type=positive, default=20)
    collect.add_argument('--output', type=Path, default=Path(__file__).parent / 'data' / 'raw')
    collect.add_argument('--stream-port', type=int, default=81)
    collect.add_argument('--timeout', type=positive, default=5)
    collect.add_argument('--thermal-hz', type=positive, default=10)
    collect.add_argument('--no-thermal', action='store_true')
    collect.add_argument('--scene', default='unspecified')
    collect.add_argument('--distance-m', type=positive)
    collect.set_defaults(function=record)
    review = commands.add_parser('play', help='按接收时间间隔回放 RGB 帧（需要 OpenCV GUI）')
    review.add_argument('clip', type=Path)
    review.add_argument('--thermal', action='store_true', help='同时回放接收时间附近的热成像，仅为近似配对')
    review.set_defaults(function=play)
    annotate = commands.add_parser('label', help='保存人工确认的单人动作时间段')
    annotate.add_argument('clip', type=Path)
    annotate.add_argument('--start', type=float, required=True)
    annotate.add_argument('--end', type=float, required=True)
    annotate.add_argument('--action', choices=ACTIONS, required=True)
    annotate.add_argument('--rgb-presence', choices=PRESENCE, default='unknown')
    annotate.add_argument('--thermal-presence', choices=PRESENCE, default='unknown')
    annotate.add_argument('--note', default='')
    annotate.set_defaults(function=label)
    args = parser.parse_args()
    try:
        return args.function(args)
    except (OSError, ValueError, ImportError, http.client.HTTPException) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
