"""Local integration fixture, never a model or real device. Python 3.10+, stdlib only.

python tools/demo_gateway.py --port 8876 [--jpeg path/to/test.jpg]
Android emulator host: ws://10.0.2.2:8876/ws; thermal: http://10.0.2.2:8876/thermal
POST /scenario with {"scenario":"normal|fall|stale|malformed|reset|breathing|fusion"}.
"""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import time

scenario = "normal"
jpeg = None
yolo_started = False

def thermal():
    values = []
    for y in range(24):
        for x in range(32):
            head = math.exp(-((x-18)**2/8+(y-7)**2/7))
            body = math.exp(-((x-18)**2/17+(y-15)**2/27))
            values.append(round(21.2+13.1*max(head, body)+.5*math.sin(x*.7+y*.5), 2))
    return {"kind":"thermal", "width":32,"height":24,"temperatures":values,
            "data_age_ms":60000 if scenario == "stale" else 0,"is_demo":True}

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_): pass
    def send_data(self, code, data, kind="application/json"):
        self.send_response(code); self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(data)
    def do_POST(self):
        global scenario, yolo_started
        if self.path in ('/actions/start', '/actions/stop'):
            yolo_started = self.path.endswith('/start')
            self.send_data(200, json.dumps({'state':'loading' if yolo_started else 'idle', 'is_demo':True}).encode()); return
        try:
            if self.path != "/scenario": raise ValueError()
            size = int(self.headers.get("Content-Length", "0"))
            if size < 1 or size > 1024: raise ValueError()
            choice = json.loads(self.rfile.read(size))["scenario"]
            if choice not in {"normal","fall","stale","malformed","reset","breathing","fusion","yolo_loading","yolo_error","yolo_malformed","yolo_unknown","yolo_fall","yolo_empty"}: raise ValueError()
            scenario = choice
            self.send_data(200, json.dumps({"scenario":scenario}).encode())
        except (ValueError, KeyError): self.send_data(400,b'{}')
    def do_GET(self):
        if self.path == '/actions/status':
            state = 'idle' if not yolo_started else 'loading' if scenario=='yolo_loading' else 'error' if scenario=='yolo_error' else 'running'
            data = {'state':state, 'is_demo':True, 'stale':scenario=='stale', 'frame_age_ms':60000 if scenario=='stale' else 30,
                    'receive_fps':24.0, 'width':640, 'height':480,
                    'prediction':{'type':'prediction', 'detected_people':-1 if scenario=='yolo_malformed' else 0 if scenario=='yolo_empty' else 1,
                                  'processing_ms':31.0, 'scene_action':{'label':'unknown_insufficient_rgb_history' if scenario=='yolo_unknown' else 'fall_event' if scenario=='yolo_fall' else 'walking'},
                                  'static_detections':[] if scenario=='yolo_empty' else [{'label':'standing','score':0.91}]}}
            self.send_data(200,json.dumps(data).encode());return
        if self.path == "/thermal": self.send_data(200,json.dumps(thermal()).encode()); return
        if self.path == "/snapshot" and jpeg:
            self.send_data(200, jpeg, "image/jpeg"); return
        if self.path == "/mjpeg" and jpeg:
            self.send_response(200);self.send_header("Content-Type","multipart/x-mixed-replace; boundary=frame");self.end_headers()
            try:
                while True:
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n')
                    self.wfile.flush();time.sleep(.2)
            except (OSError,ConnectionError):pass
            self.close_connection=True;return
        if self.path != "/ws" or self.headers.get("Upgrade", "").lower() != "websocket":
            self.send_data(404,b'{"error":"test fixture only"}'); return
        key = self.headers.get("Sec-WebSocket-Key", "")
        accept = base64.b64encode(hashlib.sha1((key+"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
        self.send_response(101); self.send_header("Upgrade", "websocket"); self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept); self.end_headers()
        previous = None
        try:
            while True:
                current = scenario
                if current != previous:
                    if current == "reset": self.packet({"kind":"alarm_reset","mode":"motion"})
                    if current == "breathing": self.packet({"kind":"mode_change","mode":"breathing"})
                    previous = current
                self.packet({"kind":"radar","status":"FALL_PERSON" if current=="fall" else
                    "STATIC_PERSON" if current=="breathing" else "BAD_STATUS" if current=="malformed" else "ACTIVE_PERSON",
                    "mode":"breathing" if current=="breathing" else "motion","confidence":.87,
                    "data_age_ms":60000 if current=="stale" else -1 if current=="malformed" else 0,
                    "paused":current=="fall","is_demo":True})
                if current not in {"stale","malformed"}:
                    self.packet({"kind":"vision","posture":"站立","action":"行走（测试输出）","data_age_ms":0,"is_demo":True})
                if current=="fusion":
                    self.packet({"kind":"fusion","presence":"suspected","detail":"测试网关的融合状态示例，非现场结果","data_age_ms":0,"is_demo":True})
                time.sleep(1)
        except (OSError, ConnectionError): pass
        self.close_connection = True
    def packet(self, value):
        value["is_demo"] = True
        data = json.dumps(value,ensure_ascii=False).encode()
        head = bytes([0x81,len(data)]) if len(data)<126 else b'\x81\x7e'+struct.pack('!H',len(data))
        self.wfile.write(head+data); self.wfile.flush()

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",default="127.0.0.1"); parser.add_argument("--port",type=int,default=8876)
    parser.add_argument("--jpeg",type=Path)
    args=parser.parse_args()
    if args.jpeg: jpeg=args.jpeg.read_bytes()
    print(f"TEST GATEWAY ONLY: http://{args.host}:{args.port}; all packets have is_demo=true",flush=True)
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()
