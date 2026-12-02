# Visual_recognition · 云波安视

ESP32-S3 采集 + 电脑端识别的救援头盔原型：RGB 摄像头、32×24 热成像阵列、毫米波雷达三路数据，电脑端运行 YOLO/时序模型并通过网页工作台展示，安卓 App 供现场人员查看画面、状态与告警。

> 当前是科研项目原型，尚未完成实体头盔与现场验收。七类动作识别目标（总体 ≥95%、每类召回 ≥90%）尚未达成，历史测试结果见 [host_action/docs/reports](host_action/docs/reports/)。

## 仓库结构

| 目录 | 内容 |
|---|---|
| `main/`、`components/` | ESP32-S3 固件：OV2640 摄像头、MLX90642BCB 热成像、Wi-Fi 配网、雷达 UART/TCP 桥接 |
| `host_action/` | 电脑端采集、训练、推理、网页工作台（YOLO 姿态/动作、热成像有人判断、DeepSeek 对话代理） |
| `android/` | 云波安视安卓 App（原生 Java + Android Views），源码与调试 APK |
| `docs/` | 固件/相机预览资料与工程笔记 |
| `artifacts/` | 本机固件烧录与恢复产物（不入库） |

## 快速开始

### 1. ESP32 固件

需要 ESP-IDF 环境（本机为 `/home/violet/esp/esp-idf`）：

```bash
source /home/violet/esp/esp-idf/export.sh
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyACM0 flash monitor
```

`sdkconfig` 与 `sdkconfig.defaults` 已包含双摄像头 HTTP 服务与雷达 TCP 桥接所需的 socket 配置。

### 2. 电脑端工作台

```bash
cd host_action
bash 网页动作识别.sh --board http://<ESP32-IP>
```

浏览器打开 `http://127.0.0.1:8765/`。安卓真机访问时加 `--host 0.0.0.0`，并在 `action_web_server.py` 顶部或环境变量 `DEEPSEEK_API_KEY` 配置 DeepSeek Key。详细说明见 [host_action/README.md](host_action/README.md) 与 [网页动作识别.md](host_action/网页动作识别.md)。

> `host_action/data/`（约 3 GB 训练素材与实验记录）和 `host_action/weights/`（模型权重）不纳入 Git，仅保留在本机。关键训练报告已复制到 `host_action/docs/reports/`。

### 3. 安卓 App

用 Android Studio 打开 `android/`，或：

```bash
cd android
./gradlew assembleDebug
```

当前调试包：[云波安视-v1.4-debug.apk](android/安装包/云波安视-v1.4-debug.apk)。安装与接入说明见 [android/README.md](android/README.md)，接口格式见 [接入协议.md](android/接入协议.md)。

## 数据与隐私

- 对话与截图会发送到 DeepSeek 云端，仅在用户主动添加截图后发送；API Key 只保存在电脑端。
- 仓库不包含训练数据、模型权重、APK 构建缓存与验证截图。

## 历史文档

- [项目交接（2026-10-19）](HANDOFF.md)
- [工程笔记](docs/notes/)
- [安卓更新记录 v1.4](android/更新记录-v1.4.md)
