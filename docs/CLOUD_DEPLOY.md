# 云端部署与数据链路

本目录的看板已部署到华为云 ECS，现场电脑的实时判定结果可推送到云端，任何浏览器都能查看。

## 云上信息（比赛部署实例）

| 项目 | 值 |
|------|-----|
| 云端看板地址 | http://121.36.28.179:8765 |
| ECS | kc2.small.2（1C/2G ARM）· Ubuntu 22.04 ARM · cn-north-4a |
| 公网 IP | 121.36.28.179（按流量 5Mbps） |
| 上行端口 | 同源 8765（页面 + WebSocket + /ingest 三合一） |
| 资源创建方式 | 码道 CodeArts + huaweicloud-terraform-generator（/terraform 目录） |

## 链路架构

```
现场电脑（IWR1843 + main.py 推理）
   │  tools/forward_to_cloud.py 读取本地 ws://127.0.0.1:8765/ws
   │  POST /ingest  （X-Auth-Token 鉴权）
   ▼
云端 ECS cloud_gateway.py
   ├─ GET /          → 看板页面（index.html）
   ├─ WS  /ws        → 实时事件广播给所有观看者（含 data_age_ms）
   └─ POST /ingest   → 现场上行入口（Token 校验，1MB 上限）
   ▼
评委/指挥端浏览器 → http://121.36.28.179:8765 实时状态 + 空间地图
```

## 部署步骤（在 ECS 上）

```bash
# 1. 克隆仓库并启动网关（纯标准库，无需 pip install）
git clone -b radar-rescue https://github.com/Luna-dusk/Visual_recognition.git /opt/yanbo
cp /opt/yanbo/cloud_gateway.py /opt/gateway.py   # 脚本需与 web_dashboard/ 同目录
cd /opt

# 2. 启动（TOKEN 换成自己的随机字符串，与现场端一致）
nohup python3 gateway.py --port 8765 --upstream-token '<TOKEN>' > /opt/gateway.log 2>&1 &

# 3. 验证
curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8765   # 期望 200
```

systemd 常驻（开机自启 + 崩溃重启）：

```ini
# /etc/systemd/system/dashboard.service
[Unit]
Description=Yanbo Cloud Gateway
After=network.target
[Service]
WorkingDirectory=/opt
ExecStart=/usr/bin/python3 /opt/gateway.py --port 8765 --upstream-token <TOKEN>
Restart=always
[Install]
WantedBy=multi-user.target
```

```bash
systemctl daemon-reload && systemctl enable --now dashboard
```

## 现场端启动（推数据上云）

现场电脑在 `main.py` 之外另开一个终端：

```powershell
python tools/forward_to_cloud.py --cloud http://121.36.28.179:8765 --token <同一个TOKEN>
```

转发器自动重连：本地程序没跑时每 2~30 秒退避重试，云端不通时推送失败自动等待，都不影响 main.py 本身。

## 安全说明

- `/ingest` 用 Token 鉴权（constant-time 比较），防止任意人伪造判定
- 上行体 1MB 上限、JSON 校验，异常输入直接 4xx
- 安全组仅放行 22/8765/8766；8766 当前未监听（保留）
- 演示结束执行 `terraform destroy` 释放全部资源（EIP 已设随实例删除）

## 验证记录

本地端到端测试通过：真实 `RealtimeWebServer`（8765）→ `forward_to_cloud.py` → 云网关 → 观看者 WebSocket 收到 `FALL_PERSON` 事件，`data_age_ms` 正确注入。公网 `curl http://121.36.28.179:8765` 返回 200。
