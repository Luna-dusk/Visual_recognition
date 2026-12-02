"""Launch online ESP32 action inference; save prediction text only, never video."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
WEIGHTS = BASE / 'data/runs/public_refinement_20261017/linear_focal0_seed73/best.pt'


def camera_urls(board):
    if '://' not in board:
        board = 'http://' + board
    parts = urllib.parse.urlsplit(board)
    if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username or parts.password:
        raise ValueError('请输入摄像头网页地址，例如 http://172.20.10.13/')
    if parts.path not in ('', '/') or parts.query or parts.fragment:
        raise ValueError('请输入摄像头首页地址，不要包含 /stream 或 /status')
    hostname = '[' + parts.hostname + ']' if ':' in parts.hostname else parts.hostname
    return (urllib.parse.urlunsplit((parts.scheme, parts.netloc, '/status', '', '')),
            urllib.parse.urlunsplit((parts.scheme, hostname + ':81', '/stream', '', '')))


def main():
    parser = argparse.ArgumentParser(description='ESP32 在线动作测试：YOLO 跟踪 + 当前视频动作模型；不录制素材、不训练')
    parser.add_argument('board', nargs='?', help='摄像头首页地址，可省略后输入')
    parser.add_argument('--seconds', type=float, help='运行秒数，默认持续运行；窗口按 Q / ESC 或终端 Ctrl+C 退出')
    parser.add_argument('--no-show', action='store_true', help='仅终端显示预测，不打开预览窗口')
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error('--seconds 必须大于零')
    board = args.board or input('ESP32 摄像头网页地址: ').strip()
    try:
        status_url, stream_url = camera_urls(board)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(status_url, timeout=5) as response:
            status = json.load(response)
        if not isinstance(status, dict):
            raise ValueError('摄像头 /status 未返回 JSON 对象')
    except (ValueError, OSError, urllib.error.URLError) as error:
        parser.exit(2, f'摄像头连接失败：{error}\n请检查当前 IP、板子电源及电脑网络；尚未启动识别。\n')
    print('摄像头状态:', json.dumps(status, ensure_ascii=False), flush=True)
    if status.get('active'):
        parser.exit(2, '摄像头视频连接正在使用中。请先暂停原网页的视频，稍等几秒后重新启动测试。\n')
    print('SCENE=视频动作；RAW=原始候选；YOLO STATIC=独立九类静态姿态。未知仍显示未知。', flush=True)
    print('动作对照：standing站立 walking走路 running跑步 fall_event摔倒 '
          'prone趴下 squatting蹲下 curled_up蜷缩。', flush=True)
    print('只保存预测文字日志，不保存摄像头图片/视频，不进行训练。', flush=True)
    runs = BASE / 'data/runs'
    with (runs / 'gpu_training.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, 'GPU 正被另一项任务使用，本次未启动。\n')
        stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
        output = runs / ('esp32_live_' + stamp) / 'predictions.jsonl'
        command = [sys.executable, '-u', str(BASE / 'predict_tracked_actions.py'),
                   '--source', stream_url, '--video-weights', str(WEIGHTS),
                   '--polar-weights', str(BASE / 'data/runs/polar_full_20261017/small_640/weights/best.pt'),
                   '--jsonl', str(output), '--device', 'cuda:0']
        if not args.no_show:
            command.append('--show')
        if args.seconds is not None:
            command += ['--max-seconds', str(args.seconds)]
        environment = os.environ.copy()
        environment['YOLO_CONFIG_DIR'] = str(BASE / '.cache/ultralytics')
        font_dir = Path('/usr/share/fonts/truetype/dejavu')
        if font_dir.is_dir():
            environment.setdefault('QT_QPA_FONTDIR', str(font_dir))
        print('预测日志:', output, flush=True)
        try:
            result = subprocess.run(command, cwd=BASE, env=environment)
        except KeyboardInterrupt:
            print('\n已停止实时测试。', flush=True)
            return 130
        print('本次没有动作真值标注，日志本身不能计算准确率。', flush=True)
        return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
