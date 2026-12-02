"""Local camera workbench: one ESP32 connection shared by browser and models."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

from http_mjpeg import LatestHTTPMJPEGCapture
from live_esp32_actions import camera_urls, BASE, WEIGHTS

PAGE = BASE.parent / 'components/BSP/RGB_camera/camera_web.html'
POLAR = BASE / 'data/runs/polar_full_20261017/small_640/weights/best.pt'

# 优先读取环境变量；否则读取同目录下不入库的 .deepseek_key 文件。
DEEPSEEK_API_KEY = os.environ.get('DEEPSEEK_API_KEY', '').strip()
if not DEEPSEEK_API_KEY:
    _local_key = Path(__file__).with_name('.deepseek_key')
    if _local_key.is_file():
        DEEPSEEK_API_KEY = _local_key.read_text(encoding='utf-8').strip()
DEEPSEEK_BASE_URL = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')
DEEPSEEK_MODEL = os.environ.get('DEEPSEEK_MODEL', 'deepseek-flash')

AI_SYSTEM_PROMPT = """你是“云波安视”现场监测系统的 AI 助手，服务对象是救援现场人员。
回答要求：
1. 使用简体中文，简洁、具体、可执行；先给结论，再给必要的解释。
2. 严格区分“设备数据”和“推测”。只依据用户消息和“当前现场上下文”回答，不要编造雷达、温度、人数、动作或位置读数。
3. 上下文里的数据可能过期或来自演示/测试。数据不足、相互矛盾或已过期时，直接说明，不要补全。
4. 不能声称已经报警、通知他人、控制设备或解除告警；需要人工操作时明确说明。
5. 涉及危险时，先提醒确保人员安全并联系现场负责人；AI 回复不能替代现场安全判断。
6. 用户附上现场截图时，只描述画面中能确认的内容；看不清就说看不清。"""


class ChatError(Exception):
    """A client-visible AI chat failure with an HTTP status."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class ChatService:
    """Small DeepSeek proxy so the API key stays on the PC."""

    MAX_BODY = 12 * 1024 * 1024
    MAX_IMAGE_CHARS = 9 * 1024 * 1024

    def __init__(self):
        self.key = DEEPSEEK_API_KEY.strip()
        self.base = DEEPSEEK_BASE_URL.rstrip('/')
        self.model = DEEPSEEK_MODEL

    def configured(self):
        return bool(self.key) and not self.key.startswith('sk-在这里')

    def complete(self, request):
        if not self.configured():
            raise ChatError('尚未配置 DeepSeek API Key：请设置环境变量 DEEPSEEK_API_KEY，'
                            '或将 Key 写入 host_action/.deepseek_key 后重启服务。', 503)
        messages = request.get('messages')
        if not isinstance(messages, list) or not messages:
            raise ChatError('缺少对话内容')
        clean = []
        for item in messages[-24:]:
            if not isinstance(item, dict):
                continue
            role, content = item.get('role'), item.get('content')
            if role not in ('user', 'assistant') or not isinstance(content, str):
                continue
            content = content.strip()
            if content:
                clean.append({'role': role, 'content': content[:6000]})
        if not clean or clean[-1]['role'] != 'user':
            raise ChatError('最后一条消息必须来自用户')

        context = request.get('context')
        context = context.strip()[:6000] if isinstance(context, str) else ''
        system = AI_SYSTEM_PROMPT
        if context:
            system += '\n\n当前现场上下文（由客户端提供，可能不是实时数据）：\n' + context
        api_messages = [{'role': 'system', 'content': system}] + clean

        image = request.get('image')
        if image:
            if not isinstance(image, str) or not image.startswith('data:image/') \
                    or len(image) > self.MAX_IMAGE_CHARS:
                raise ChatError('图片格式或大小无效（只接受 data:image/... 且上限约 6 MB）')
            last = api_messages[-1]
            last['content'] = [
                {'type': 'text', 'text': last['content']},
                {'type': 'image_url', 'image_url': {'url': image}},
            ]

        payload = {'model': self.model, 'messages': api_messages,
                   'stream': False, 'max_tokens': 1600}
        request_object = urllib.request.Request(
            self.base + '/chat/completions',
            data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json',
                     'Authorization': 'Bearer ' + self.key},
            method='POST')
        try:
            with urllib.request.urlopen(request_object, timeout=90) as response:
                data = json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as error:
            detail = ''
            try:
                body = json.loads(error.read().decode('utf-8'))
                detail = (body.get('error') or {}).get('message', '') if isinstance(body, dict) else ''
            except Exception:
                pass
            raise ChatError('DeepSeek 接口返回 HTTP %s%s' % (
                error.code, ('：' + detail) if detail else ''), 502)
        except urllib.error.URLError as error:
            raise ChatError('无法连接 DeepSeek：%s' % error.reason, 502)
        except TimeoutError:
            raise ChatError('DeepSeek 响应超时，请稍后重试', 504)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ChatError('DeepSeek 返回了无法解析的数据', 502)

        choices = data.get('choices') if isinstance(data, dict) else None
        message = (choices[0].get('message') or {}) if choices and isinstance(choices[0], dict) else {}
        reply = message.get('content') or ''
        if isinstance(reply, list):
            reply = ''.join(part.get('text', '') for part in reply if isinstance(part, dict))
        reply = reply.strip() if isinstance(reply, str) else ''
        if not reply:
            raise ChatError('模型没有返回可显示的答复', 502)
        return reply


class CameraBroker:
    def __init__(self, board, capture_factory=None):
        self.board = board.rstrip('/')
        self.stream = camera_urls(board)[1]
        self.factory = capture_factory or (lambda url: LatestHTTPMJPEGCapture(url, timeout=8, reconnect=True))
        self.lock = threading.RLock()
        self.capture = None
        self.clients = 0

    def request(self, path, method='GET'):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(self.board + path, method=method,
                                         data=b'' if method == 'POST' else None)
        with opener.open(request, timeout=5) as response:
            return response.read(1024 * 1024), response.headers.get('Content-Type', 'application/octet-stream')

    @contextmanager
    def subscribe(self):
        with self.lock:
            if self.capture is None:
                status = json.loads(self.request('/status')[0])
                if status.get('active'):
                    raise RuntimeError('摄像头正在被其他网页使用，请先暂停原视频页')
                self.capture = self.factory(self.stream)
            capture = self.capture
            self.clients += 1
        try:
            yield capture
        finally:
            with self.lock:
                self.clients -= 1
                if not self.clients and self.capture is capture:
                    timer = threading.Timer(2, self._release_unused, args=(capture,))
                    timer.daemon = True
                    timer.start()

    def _release_unused(self, capture):
        with self.lock:
            if not self.clients and self.capture is capture:
                self.capture = None
                capture.release()

    def close(self):
        with self.lock:
            if self.capture is not None:
                capture, self.capture = self.capture, None
                capture.release()

    def snapshot(self):
        with self.lock:
            if self.capture is None:
                return {'receive_fps': 0., 'frame_age_ms': None, 'width': None, 'height': None}
            latest = self.capture.peek()
            return {'receive_fps': self.capture.receive_fps(),
                    'frame_age_ms': (time.monotonic() - latest[1]) * 1000 if latest else None,
                    'width': latest[2].shape[1] if latest else None,
                    'height': latest[2].shape[0] if latest else None}


class ActionWorker:
    def __init__(self, source):
        self.source = source
        self.lock = threading.RLock()
        self.process = None
        self.gpu_lock = None
        self.log = None
        self.row = None
        self.updated = 0.
        self.last_viewed = 0.
        self.state, self.message = 'idle', '选择动作识别后启动'

    def start(self):
        with self.lock:
            self.last_viewed = time.monotonic()
            if self.process is not None and self.process.poll() is None:
                return
            gpu = (BASE / 'data/runs/gpu_training.lock').open('a')
            try:
                fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                gpu.close()
                raise RuntimeError('GPU 正被其他任务使用，请稍后再试')
            stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
            run = BASE / 'data/runs' / ('web_actions_' + stamp)
            run.mkdir()
            output = run / 'predictions.jsonl'
            log = (run / 'worker.log').open('w')
            command = [sys.executable, '-u', str(BASE / 'predict_tracked_actions.py'),
                       '--source', self.source, '--video-weights', str(WEIGHTS),
                       '--polar-weights', str(POLAR), '--jsonl', str(output), '--device', 'cuda:0']
            command += ['--stream-timeout', '8', '--reconnect-stream']
            environment = os.environ.copy()
            environment['YOLO_CONFIG_DIR'] = str(BASE / '.cache/ultralytics')
            try:
                process = subprocess.Popen(command, cwd=BASE, env=environment, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            except Exception:
                log.close()
                gpu.close()
                raise
            self.process, self.gpu_lock, self.log = process, gpu, log
            self.row = None
            self.state, self.message = 'loading', '正在加载动作模型…'
            (run / 'worker.json').write_text(json.dumps({'pid': process.pid, 'command': command,
                                                        'video_recording': False}, ensure_ascii=False, indent=2))
            threading.Thread(target=self._monitor, args=(process, output, gpu, log), daemon=True).start()

    def _monitor(self, process, output, gpu, log):
        position = 0
        try:
            while process.poll() is None:
                if output.exists():
                    with output.open() as stream:
                        stream.seek(position)
                        while True:
                            before = stream.tell()
                            line = stream.readline()
                            if not line.endswith('\n'):
                                position = before
                                break
                            position = stream.tell()
                            row = json.loads(line)
                            if row.get('type') == 'prediction':
                                with self.lock:
                                    if self.process is process:
                                        self.row, self.updated = row, time.monotonic()
                                        self.state, self.message = 'running', '动作识别中'
                with self.lock:
                    expired = self.process is process and time.monotonic() - self.last_viewed > 15
                if expired:
                    self.stop()
                    return
                time.sleep(.2)
            with self.lock:
                if self.process is process:
                    self.row = None
                    self.state = 'error'
                    self.message = '识别已停止，请重新开始；同时确认摄像头连接正常'
                    self.process = None
        finally:
            gpu.close()
            log.close()
            with self.lock:
                if self.gpu_lock is gpu:
                    self.gpu_lock = None
                    self.log = None

    def stop(self):
        with self.lock:
            process = self.process
            gpu = self.gpu_lock
            self.process = None
            self.row = None
            self.state, self.message = 'idle', '动作识别已暂停'
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        with self.lock:
            if gpu is not None:
                gpu.close()
                if self.gpu_lock is gpu:
                    self.gpu_lock = None

    def snapshot(self):
        with self.lock:
            self.last_viewed = time.monotonic()
            fresh = self.row is not None and time.monotonic() - self.updated < 1.5
            return {'state': self.state, 'message': self.message,
                    'prediction': self.row if fresh else None, 'stale': self.row is not None and not fresh}


class WorkbenchServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, board):
        super().__init__(address, WorkbenchHandler)
        self.broker = CameraBroker(board)
        self.worker = ActionWorker(f'http://127.0.0.1:{self.server_port}/camera/stream')
        self.chat = ChatService()
        self.allowed_origins = {board.rstrip('/'), f'http://127.0.0.1:{self.server_port}',
                                f'http://localhost:{self.server_port}'}


class WorkbenchHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def send_headers(self, status, content_type, size=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        origin = self.headers_origin()
        if origin in self.server.allowed_origins:
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Vary', 'Origin')
        if size is not None:
            self.send_header('Content-Length', str(size))
        self.end_headers()

    def headers_origin(self):
        return self.headers.get('Origin')

    def origin_allowed(self):
        origin = self.headers_origin()
        if origin is None:
            return True
        if origin in self.server.allowed_origins:
            return True
        host = self.headers.get('Host')
        return bool(host) and origin in ('http://' + host, 'https://' + host)

    def send_json(self, data, status=200):
        encoded = json.dumps(data, ensure_ascii=False).encode()
        try:
            self.send_headers(status, 'application/json; charset=utf-8', len(encoded))
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError):
            pass  # A paused/switched browser may cancel its outstanding request.

    def do_OPTIONS(self):
        if not self.origin_allowed():
            return self.send_json({'message': 'Origin not allowed'}, 403)
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', self.headers_origin())
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        try:
            if path == '/':
                config = json.dumps({'gateway': True, 'board': self.server.broker.board}).replace('<', '\\u003c')
                page = PAGE.read_text().replace('<script>\n', '<script>\nwindow.WORKBENCH_CONFIG=' + config + ';\n', 1).encode()
                self.send_headers(200, 'text/html; charset=utf-8', len(page))
                self.wfile.write(page)
            elif path == '/actions/status':
                data = self.server.worker.snapshot()
                data.update(self.server.broker.snapshot())
                self.send_json(data)
            elif path == '/ai/status':
                self.send_json({'configured': self.server.chat.configured(),
                                'model': DEEPSEEK_MODEL})
            elif path == '/camera/stream':
                self.stream()
            elif path in ('/status', '/capture', '/thermal/status', '/thermal/frame'):
                data, mime = self.server.broker.request(path)
                self.send_headers(200, mime, len(data))
                self.wfile.write(data)
            else:
                self.send_json({'message': 'Not found'}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            if not getattr(self, '_stream_started', False):
                self.send_json({'message': str(error)}, 503)

    def do_POST(self):
        if not self.origin_allowed():
            return self.send_json({'message': 'Origin not allowed'}, 403)
        path = urllib.parse.urlsplit(self.path).path
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            length = 0
        limit = ChatService.MAX_BODY if path == '/ai/chat' else 2048
        if length < 0 or length > limit:
            self.close_connection = True
            return self.send_json({'message': 'Request too large'}, 413)
        body = self.rfile.read(length)
        try:
            if path == '/actions/start':
                self.server.worker.start()
                self.send_json(self.server.worker.snapshot())
            elif path == '/actions/stop':
                self.server.worker.stop()
                self.send_json(self.server.worker.snapshot())
            elif path == '/mode':
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                mode = query.get('mode', [''])[0]
                if mode not in ('fast', 'clear'):
                    return self.send_json({'message': 'Invalid mode'}, 400)
                data, mime = self.server.broker.request('/mode?mode=' + mode, 'POST')
                self.send_headers(200, mime, len(data))
                self.wfile.write(data)
            elif path == '/ai/chat':
                try:
                    request = json.loads(body.decode('utf-8') or '{}')
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return self.send_json({'message': '请求 JSON 无效'}, 400)
                if not isinstance(request, dict):
                    return self.send_json({'message': '请求 JSON 无效'}, 400)
                self.send_json({'reply': self.server.chat.complete(request)})
            else:
                self.send_json({'message': 'Not found'}, 404)
        except ChatError as error:
            self.send_json({'message': str(error)}, error.status)
        except Exception as error:
            self.send_json({'message': str(error)}, 503)

    def stream(self):
        with self.server.broker.subscribe() as capture:
            self.connection.settimeout(5)
            self.send_headers(200, 'multipart/x-mixed-replace; boundary=workbench')
            self._stream_started = True
            self.close_connection = True
            sequence = 0
            while not capture.stopped.is_set():
                with capture.condition:
                    capture.condition.wait_for(lambda: capture.stopped.is_set() or capture.error is not None or
                                              (capture.latest is not None and capture.latest[0] != sequence), timeout=1)
                    if capture.error is not None:
                        return
                    if capture.latest is None or capture.latest[0] == sequence:
                        continue
                    sequence = capture.latest[0]
                    jpeg = capture.latest_jpeg
                if jpeg is None:
                    return
                self.wfile.write(b'--workbench\r\nContent-Type: image/jpeg\r\nContent-Length: ' +
                                 str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                self.wfile.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', default='http://172.20.10.13')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--host', default='127.0.0.1',
                        help='监听地址；安卓真机访问时使用 0.0.0.0')
    args = parser.parse_args()
    camera_urls(args.board)
    board = args.board if '://' in args.board else 'http://' + args.board
    server = WorkbenchServer((args.host, args.port), board)
    runtime = BASE / 'data/runs/action_web_server.json'
    metadata = {'pid': os.getpid(), 'url': f'http://127.0.0.1:{server.server_port}/',
                'board': board, 'state': 'running', 'video_recording': False}
    runtime.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    def interrupt(signum, frame):
        print(f'Shutdown requested by signal {signum}', flush=True)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    print(f'Camera workbench: http://127.0.0.1:{server.server_port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.worker.stop()
        server.broker.close()
        server.server_close()
        metadata['state'] = 'stopped'
        runtime.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
