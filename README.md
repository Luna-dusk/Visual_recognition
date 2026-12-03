# Visual_recognition · 云波安视

面向救援头盔场景的多传感器人员监测原型：ESP32-S3 负责采集 RGB 画面、32×24 热成像阵列和毫米波雷达数据，电脑端运行 YOLO 姿态/动作模型并通过网页工作台展示，安卓 App 供现场人员查看实时画面、设备状态和告警记录。

> **项目状态**：科研/竞赛原型，尚未完成实体头盔与真实火场验收。七类动作识别目标（总体准确率 ≥95%、每类召回 ≥90%）**尚未达成**，热成像与雷达结果也不能替代现场安全判断。历史指标和局限见 [动作类别与模型状态](#动作类别与模型状态)。

---

## 目录

- [系统架构](#系统架构)
- [硬件组成](#硬件组成)
- [功能一览](#功能一览)
- [仓库结构](#仓库结构)
- [快速开始](#快速开始)
- [完整启动流程](#完整启动流程)
- [端口与接口](#端口与接口)
- [动作类别与模型状态](#动作类别与模型状态)
- [配置说明](#配置说明)
- [数据说明](#数据说明)
- [常见问题](#常见问题)
- [文档索引](#文档索引)
- [安全与隐私](#安全与隐私)

---

## 系统架构

```mermaid
flowchart LR
    subgraph E["ESP32-S3 头盔端"]
        CAM["OV2640 摄像头"]
        TH["MLX90642BCB 热阵列<br/>32×24"]
        RAD["IWR1843 毫米波雷达"]
    end

    subgraph P["电脑端"]
        WB["host_action 工作台 :8765<br/>YOLO 姿态/动作 · 热像 · DeepSeek 代理"]
        RB["雷达后端（本仓库外）<br/>WebSocket :8767"]
    end

    APP["安卓 App<br/>监测 / 感知 / 助手 / 记录 / 设备"]

    CAM -->|"HTTP :81 /stream"| WB
    TH -->|"HTTP /thermal/frame"| WB
    RAD -->|"UART → TCP :3333"| RB
    WB -->|"HTTP / WebSocket"| APP
    RB -->|"WebSocket"| APP
```

设计原则：**ESP32 只采集，电脑负责推理，手机只展示**。手机不运行 YOLO、雷达或呼吸模型，也不自行把单路结果包装成多传感器融合结论。

- **RGB**：电脑端用 YOLO Pose 提取人体关键点，再运行时序动作模型；工作台只向 ESP32 建立一条视频连接，再分发给网页和识别进程。
- **热成像**：原始温度矩阵单独做有人/无人判断，不使用单一高温阈值代替。
- **雷达**：ESP32 把 IWR1843 的 UART 数据桥接为 TCP，雷达后端（独立项目）解析后通过 WebSocket 提供状态与告警。
- **AI 助手**：安卓端和网页共用电脑端 `host_action` 的 DeepSeek 代理，API Key 只保存在电脑。

---

## 硬件组成

| 部件 | 型号 / 规格 | 作用 |
|---|---|---|
| 主控 | ESP32-S3-CAM N16R8（16 MB Flash + 8 MB PSRAM） | 采集、Wi-Fi、HTTP/TCP 服务 |
| RGB 摄像头 | OV2640 | 320×240 流畅 / 640×480 清晰，MJPEG |
| 热成像 | MLX90642BCB，32×24 温度阵列，I²C 地址 0x66 | 人体存在辅助判断 |
| 毫米波雷达 | TI IWR1843 | 人员活动、呼吸、跌倒线索 |
| 终端 | Android 8.0+ 手机 / 平板 | 现场查看与告警记录 |

接线与引脚说明见 [RGB 摄像头文档](components/BSP/RGB_camera/README.md) 和 [热成像文档](components/BSP/Thermal_imaging/README.md)。热成像默认 SDA=GPIO2、SCL=GPIO14，使用独立 I²C 控制器，不占用摄像头引脚。

---

## 功能一览

### ESP32 固件

- 摄像头网页预览、MJPEG 推流、单张 JPEG 下载、流畅/清晰模式切换。
- 32×24 热成像网页预览、自动色阶、最低/最高/中心温度、PNG 下载。
- SoftAP + Captive Portal 网页配网，Wi-Fi 凭据保存到 NVS。
- IWR1843 雷达 UART 诊断与 TCP 桥接（默认端口 3333）。
- 双 HTTP 服务 + 雷达 TCP 并发，`CONFIG_LWIP_MAX_SOCKETS=16`。

### 电脑端 `host_action`

- 网页工作台 `http://127.0.0.1:8765/`，RGB、热成像、动作识别共用一个页面。
- 单路 ESP32 视频连接复用，避免多客户端争用摄像头。
- YOLO 人物检测/跟踪、静态姿态、连续动作推理。
- 热成像有人/无人模型与训练脚本。
- 数据采集、标注、审核、训练、离线预测和单元测试脚本。
- DeepSeek 对话代理：`/ai/chat`、`/ai/status`，供网页和安卓共用。

### 安卓 App

- 五个页面：**监测、感知、助手、记录、设备**。
- 雷达 WebSocket、RGB MJPEG、热阵列 JSON、YOLO HTTP 独立配置。
- 数据 5 秒过期、告警锁存、已阅与电脑端 `alarm_reset` 分离。
- 本机事件记录与 JSON 导出、深色模式、大字体、宽屏/横屏适配。
- 演示模式与测试数据明确标注，不伪造现场画面。

---

## 仓库结构

```text
Visual_recognition/
├── main/                      # 固件入口 app_main
├── components/BSP/            # 摄像头、热成像、Wi-Fi、雷达、LED
│   ├── RGB_camera/            # OV2640 网页与 MJPEG
│   ├── Thermal_imaging/       # MLX90642BCB 驱动与网页
│   ├── WIFI/                  # STA + SoftAP 配网门户
│   ├── Radar_diagnostics/     # 雷达 UART 诊断与 TCP 桥接
│   └── LED_Driver/
├── managed_components/        # esp32-camera、esp_jpeg
├── host_action/               # 电脑端：采集 / 训练 / 推理 / 工作台
│   ├── action_web_server.py   # 网页工作台与 AI 代理
│   ├── *.py                   # 采集、审核、训练、预测、测试
│   ├── docs/reports/          # 关键训练报告（已复制入库）
│   └── data/ weights/         # 训练数据与权重，不入库
├── android/                   # 云波安视安卓 App（原生 Java）
│   ├── app/src/               # 源码与单元测试
│   ├── 安装包/                # v1.4 调试 APK
│   └── 接入协议.md            # 手机与电脑的接口约定
├── docs/                      # 相机预览资料、工程笔记
├── artifacts/                 # 本机烧录/恢复产物，不入库
├── CMakeLists.txt
├── sdkconfig / sdkconfig.defaults
├── partitions-16MiB.csv
└── README.md
```

---

## 快速开始

先完成固件、电脑端和安卓端的构建/安装，再按[完整启动流程](#完整启动流程)依次启动。

### 环境要求

| 部分 | 要求 |
|---|---|
| 固件 | ESP-IDF 5.4，目标 `esp32s3`；本机路径 `/home/violet/esp/esp-idf` |
| 电脑端 | Python 3.10+（本机为 Conda 3.14），PyTorch、Ultralytics、OpenCV、NumPy；GPU 可选但推荐 |
| 安卓 | Android Studio / JDK 25、Gradle 9.5、AGP 9.3、Android SDK 37；`minSdk=26`、`targetSdk=35` |

### 1. 编译并烧录固件

```bash
git clone https://github.com/Luna-dusk/Visual_recognition.git
cd Visual_recognition

# 本机可直接用仓库内脚本；其他机器改用自己的 ESP-IDF：
source ./esp-idf-env.sh
# source $IDF_PATH/export.sh

idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyACM0 flash monitor
```

烧录后串口应出现 `Got IP`、`OV2640 ready`、`Preview page: http://.../`。首次使用或更换 Wi-Fi 时：

1. 手机连接开发板热点 `AI巡检-XXXXXX`（开放网络）。
2. 等待配网页面自动弹出，选择 **2.4 GHz** Wi-Fi 并输入密码。
3. 保存后开发板重启并连接路由器。当前固件没有运行时重新配网入口，更换 Wi-Fi 需清除 NVS 后重启。

### 2. 启动电脑端工作台

```bash
cd host_action

# 本机脚本（内部固定了 miniconda Python，换机器请修改或直接运行下一条）
bash 网页动作识别.sh --board http://<ESP32-IP>

# 或直接运行
python action_web_server.py --board http://<ESP32-IP> --host 0.0.0.0 --port 8765
```

浏览器打开 `http://127.0.0.1:8765/`，在“摄像头”下拉框选择 **动作识别 · YOLO**。手机等局域网设备访问时使用 `http://<电脑IP>:8765/`，启动时需加 `--host 0.0.0.0`。

> 雷达 WebSocket（默认 `:8767`）由独立的雷达后端项目提供，**不在本仓库**。只启动 `host_action` 不会产生雷达数据。

### 3. 构建并安装安卓 App

```bash
cd android
./gradlew assembleDebug
```

产物：`android/app/build/outputs/apk/debug/app-debug.apk`。也可用 Android Studio 直接打开 `android/`；`local.properties` 不入库，首次打开时选择本机 SDK。

已构建的调试包：[云波安视-v1.4-debug.apk](android/安装包/云波安视-v1.4-debug.apk)。

---

## 完整启动流程

推荐按下面的顺序启动。任何一步失败，先解决该步，再继续下一步。

```text
ESP32 上电/配网 → 雷达后端（可选） → 电脑工作台 :8765 → 模拟器/真机 → App 填地址并连接 → 检查页面
```

### 1. 上电并确认 ESP32 在线

烧录或上电后，串口日志应出现：

```text
Got IP: ...
OV2640 ready
Preview page: http://<板子IP>/
```

电脑浏览器打开 `http://<板子IP>/`，能看到摄像头或热成像画面即表示固件、Wi-Fi 和采集链路正常。首次使用按[快速开始](#1-编译并烧录固件)里的配网步骤连接 **2.4 GHz** 热点；更换 Wi-Fi 需清除 NVS 后重启，当前固件没有运行时重新配网入口。

### 2. 启动雷达后端（可选）

雷达 WebSocket（默认 `ws://<电脑IP>:8767/ws`）由独立的雷达项目提供，**不在本仓库**。不启动也能使用 RGB、热像和 AI 对话，只是 App 会显示雷达不可达，监测页不会给出融合结论。

### 3. 启动电脑工作台

```bash
cd host_action
bash 网页动作识别.sh --board http://<ESP32-IP> --host 0.0.0.0
```

终端出现下面这行表示启动成功，**保持该终端不关**：

```text
Camera workbench: http://127.0.0.1:8765/
```

- 电脑浏览器打开 `http://127.0.0.1:8765/`，在“摄像头”下拉框选择 **动作识别 · YOLO**。
- 模拟器和真机都要访问电脑，所以必须加 `--host 0.0.0.0`；只监听 `127.0.0.1` 时外部设备连不上。
- 验证 AI 代理：

```bash
curl http://127.0.0.1:8765/ai/status
```

正常返回：

```json
{"configured": true, "model": "deepseek-flash"}
```

### 4. 启动模拟器或连接真机

**安卓模拟器（本机快捷脚本）**：

```bash
/home/violet/esp/android-dev/start-emulator.sh
```

保持这个终端不关，等桌面出现手机窗口。另开一个终端安装并打开 App：

```bash
/home/violet/esp/android-dev/run-app-emulator.sh
```

**真机**：安装 `android/安装包/云波安视-v1.4-debug.apk`，或开启 USB 调试后执行：

```bash
adb install -r android/安装包/云波安视-v1.4-debug.apk
adb shell am start -n com.yunbo.rescue/.MainActivity
```

### 5. 在 App「设备」页填写地址

模拟器和真机的地址不同，**模拟器里的 `127.0.0.1` 是模拟器自己，不是电脑**：

| 配置项 | 模拟器 | 真机 |
|---|---|---|
| 雷达 WebSocket | `ws://10.0.2.2:8767/ws` | `ws://电脑IP:8767/ws` |
| YOLO / 工作台根地址 | `http://10.0.2.2:8765` | `http://电脑IP:8765` |
| RGB 画面 | `http://10.0.2.2:8765/camera/stream` | `http://电脑IP:8765/camera/stream` |
| 热阵列 | `http://10.0.2.2:8765/thermal/frame` | `http://电脑IP:8765/thermal/frame` |
| AI 对话 · 电脑工作台 | `http://10.0.2.2:8765` | `http://电脑IP:8765` |

- `10.0.2.2` 是 Android 模拟器访问宿主电脑的固定地址。
- 真机填电脑的局域网 IPv4，例如 `192.168.1.10`；不能填 `127.0.0.1`。
- AI 对话这一项可留空，App 会跟随 YOLO 服务地址；只填到端口，不要加 `/ai/chat`。
- 填完点「保存并连接」。

### 6. 检查页面与 AI 助手

- **监测**：融合状态、热图、雷达/热像/RGB 各自时效；没有新鲜数据时显示等待或“无法判断”。
- **感知**：热成像/RGB/YOLO 切换；YOLO 可启动、暂停，显示人数、姿态、动作、帧率和耗时。
- **助手**：输入问题发送。电脑网页端直接打开工作台底部的「现场助手」即可，不需要填地址；安卓端才需要填上面的工作台地址。截图只有点「添加现场截图」后才发送。
- **记录 / 设备**：本机事件导出、地址配置、演示告警。

### 7. 停止

- 工作台：在运行它的终端按 `Ctrl+C`。
- 模拟器：关闭模拟器窗口，或 `adb -s emulator-5580 emu kill`。
- App 里“断开连接”只停止手机侧连接，不会停止电脑端服务或识别进程。

### 本机快捷脚本（仅当前电脑）

这些脚本位于 `/home/violet/esp/android-dev`，**不在仓库内**；换机器请直接用 Android Studio 或 `gradlew`。

| 脚本 | 作用 |
|---|---|
| `open-yunbo.sh` | 用 Android Studio 打开 `Visual_recognition/android` |
| `build-yunbo.sh` | 构建 APK；默认同时跑 Lint 和单元测试 |
| `start-emulator.sh` | 启动带窗口的 `Yunbo_API_35`（`emulator-5580`） |
| `run-app-emulator.sh` | 等待模拟器启动，安装并打开 App |

---

## 端口与接口

### ESP32

| 地址 | 用途 |
|---|---|
| `http://<板子IP>/` | 摄像头/热成像预览网页、配网入口 |
| `http://<板子IP>:81/stream` | MJPEG 视频流 |
| `http://<板子IP>/capture` | 单张 JPEG |
| `http://<板子IP>/status` | 分辨率、发送 FPS、帧大小、Wi-Fi 信号 |
| `POST http://<板子IP>/mode?mode=fast\|clear` | 切换画质 |
| `http://<板子IP>/thermal/status` | 热成像状态 |
| `http://<板子IP>/thermal/frame` | 32×24 温度矩阵 JSON |
| `tcp://<板子IP>:3333` | 雷达原始数据（供雷达后端） |

### 电脑端工作台

| 接口 | 用途 |
|---|---|
| `GET /` | 网页工作台 |
| `GET /camera/stream` | 共享的 MJPEG 画面 |
| `GET /thermal/frame` | 热阵列 JSON |
| `POST /actions/start` | 启动 YOLO 动作识别 |
| `GET /actions/status` | 状态、人数、姿态、动作、帧率、耗时 |
| `POST /actions/stop` | 暂停识别 |
| `GET /ai/status` | DeepSeek 是否已配置 |
| `POST /ai/chat` | AI 对话（可附传感器摘要与截图） |

---

## 动作类别与模型状态

### 七类连续动作

| 标签 | 含义 |
|---|---|
| `standing_still` | 站立并保持基本静止 |
| `running` | 跑步 |
| `falling` | 失衡到倒地的过程 |
| `prone_still` | 俯卧并保持静止 |
| `squatting` | 保持蹲姿 |
| `curled_up` | 蜷缩身体、手放腹部 |
| `squatting_cycle` | 反复下蹲周期 |

另有 `walking`、`sitting`、`bending`、`other`、`no_person`、`unknown` 等辅助/边界标签。定义与采集要求见 [host_action/README.md](host_action/README.md)。

### 当前指标（历史结果，不等于现场验收）

| 项目 | 结果 | 说明 |
|---|---|---|
| 七类动作测试准确率 | **42.19%（289/685）** | 目标 95% 未达成 |
| 七类单类召回目标 | ≥90% | 未达成 |
| 热成像有人/无人 | 公开室内数据测试 **98.80%**，有人召回 **98.57%** | 未通过真实部署验收 |
| 静态姿态（POLAR 九类） | 公开静态准确率 **85.38%** | 独立静态结果，不证明动态动作 |

模型权重与训练数据不在仓库中。关键报告已复制到 [`host_action/docs/reports/`](host_action/docs/reports/)，完整实验记录保存在本机 `host_action/data/runs/`。

---

## 配置说明

### DeepSeek API Key

不要把 Key 写进源码或文档。支持两种方式：

```bash
export DEEPSEEK_API_KEY="sk-..."
python action_web_server.py --board http://<ESP32-IP>
```

或写入 `host_action/.deepseek_key`（已加入 `.gitignore`，权限建议 `600`）。默认模型 `deepseek-flash`，可用 `DEEPSEEK_MODEL` 覆盖。

本机已经写入 `.deepseek_key`，启动工作台后访问 `/ai/status` 应返回 `configured: true`。网页端的「现场助手」不需要填地址；只有安卓 App 需要在「设备 → AI 对话 · 电脑工作台」填工作台根地址。

### 板子地址

`--board` 默认值 `http://172.20.10.13` 是开发阶段的历史地址，换网络后必须替换。ESP32 必须连接 **2.4 GHz** Wi-Fi；5 GHz 不可用。

### 雷达后端

本仓库只负责 ESP32 端的雷达 TCP 桥接（`:3333`）。`ws://<电脑IP>:8767/ws` 的解析、状态机和告警逻辑属于独立的雷达项目；未启动时 App 只显示雷达不可达，不影响 RGB/热像预览。

---

## 数据说明

以下内容**不纳入 Git**，只保留在本机：

| 路径 | 内容 | 约大小 |
|---|---|---|
| `host_action/data/` | 训练素材、预处理结果、实验记录 | ~3 GB |
| `host_action/weights/` | YOLO/TSM 等预训练与训练权重 | ~131 MB |
| `host_action/.deps/`、`.venv-imagegen/` | 本地依赖与虚拟环境 | ~137 MB |
| `artifacts/` | 固件烧录、恢复与容量测试产物 | ~8 MB |
| `android/app/build/`、`.gradle/`、`.idea/` | 安卓构建缓存 | 本机生成 |
| `android/local.properties` | 本机 Android SDK 路径 | 本机生成，已忽略 |

如果要把数据或权重发布到 GitHub，请使用 Git LFS 或 Release 附件，不要直接提交大文件。

---

## 常见问题

**Q：网页能打开，但没有画面？**
ESP32 同一时间只建议一个视频客户端。关闭其他摄像头网页，确认板子已连上 2.4 GHz Wi-Fi，并检查工作台日志里的 `--board` 地址。

**Q：出现 `httpd_accept_conn: error in accept (23)`？**
Socket 数量不足。仓库已把 `CONFIG_LWIP_MAX_SOCKETS` 设为 16；若仍出现，减少同时打开的摄像头页面/客户端，或重新编译烧录当前 `sdkconfig`。

**Q：手机连不上电脑服务？**
电脑端要用 `--host 0.0.0.0` 启动并放行防火墙；真机填电脑的局域网 IPv4，不能填 `127.0.0.1`。

**Q：模拟器里为什么填 `10.0.2.2`，而不是 `127.0.0.1`？**
`127.0.0.1` 永远指设备自己。在模拟器里它指 Android 虚拟机，而 8765 服务跑在宿主电脑上；`10.0.2.2` 是 Android 模拟器映射到宿主电脑回环地址的固定地址。真机则使用电脑的局域网 IP。

**Q：AI 助手提示未配置 Key？**
按[配置说明](#deepseek-api-key)设置环境变量或 `.deepseek_key`，然后重启 `action_web_server.py`。

**Q：没有雷达数据？**
先确认独立的雷达后端已启动并监听 `:8767`，再确认 App 填的是 `ws://电脑IP:8767/ws`（末尾 `/ws` 不能省）。

**Q：热成像显示未连接？**
检查 3.3 V 供电、SDA/SCL 是否接在 GPIO2/GPIO14、外部上拉是否到位；串口应出现 `MLX90642BCB initialized`。未接传感器时固件会定期探测，不会显示模拟温度。

**Q：安卓构建失败？**
确认 JDK 25、Android SDK 37 已安装，并在 Android Studio 中重新选择 SDK 生成本机 `local.properties`。首次构建需要联网下载 Gradle 与 Maven 依赖。

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [host_action/README.md](host_action/README.md) | 采集、标注、训练、推理、网页工作台的完整说明 |
| [host_action/网页动作识别.md](host_action/网页动作识别.md) | 网页工作台使用与进程管理 |
| [host_action/实时动作测试.md](host_action/实时动作测试.md) | 在线动作测试入口与结果含义 |
| [android/README.md](android/README.md) | 安卓 App 安装、页面、接入范围 |
| [android/接入协议.md](android/接入协议.md) | 雷达、热阵列、YOLO、AI 对话接口 |
| [android/DESIGN.md](android/DESIGN.md) | 安卓界面规范 |
| [android/更新记录-v1.4.md](android/更新记录-v1.4.md) | v1.4 现场助手更新说明 |
| [components/BSP/RGB_camera/README.md](components/BSP/RGB_camera/README.md) | 摄像头引脚、画质与接口 |
| [components/BSP/Thermal_imaging/README.md](components/BSP/Thermal_imaging/README.md) | 热成像接线、采集与接口 |
| [HANDOFF.md](HANDOFF.md) | 2026-10-19 项目交接与历史结论 |
| [docs/notes/](docs/notes/) | 磁盘清理、雷达建图咨询等工程笔记 |

---

## 安全与隐私

- 对话内容会发送到 DeepSeek 云端；截图只在用户点击“添加现场截图”后随该条消息发送。
- API Key 只保存在电脑端，安卓 App 不保存 Key。
- AI 回复只作辅助，不会自动报警、控制设备或解除告警，不替代现场安全判断。
- 演示模式、测试网关和真实设备数据在界面上分别标注；没有新鲜数据时显示“无法判断”，不补造读数。
- 本仓库暂未添加开源许可证（`LICENSE`），如需对外发布请先确认授权范围。
