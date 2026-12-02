> 2026-12-02：新增 **v1.4 现场助手**。安卓端加入“助手”页，电脑工作台加入对话面板，两端共用电脑上的 DeepSeek 对话服务；支持带当前现场截图提问。见 [更新记录-v1.4.md](更新记录-v1.4.md)。

本目录是 `Visual_recognition` 仓库中的安卓端源码（原 `安卓app` 文件夹）。固件在仓库根目录的 `components/`、`main/`，电脑端识别与网页工作台在 `../host_action/`。

# 云波安视 · 救援头盔 Android App 1.4

按《云波安视_项目计划书》（2026-10-19，V0.2）制作的原生 Android 第一版，主要供**现场人员查看头盔状态与画面**。界面采用深青绿、薄荷绿、温暖白与热图紫橙色；适配手机底部导航、宽屏侧边导航、系统深色模式与字体缩放。

## 安装和首次使用

1. 将 `安装包/云波安视-v1.4-debug.apk` 传到 Android 8.0 及以上手机，允许当前文件管理器安装该应用。此为开发调试版，不是应用商店发布包。
2. 首次打开是醒目标注的**演示模式**：可体验五个页面和“设备 → 体验演示告警”。热图由程序生成，RGB 不伪造现场画面。
3. 真正使用时让手机、ESP32 与推理电脑进入同一局域网。在“设备”中填写实际地址，点击“保存并连接”。空白的可选地址不会自动连接。
4. 雷达地址使用电脑端实际 WebSocket 地址；RGB 地址使用 ESP32 的 JPEG/MJPEG 端点；热阵列需要网关将 MLX90642BCB 的 768 个温度点按[接入协议](接入协议.md)输出。无需修改既有雷达模型。

地址示例中的“电脑IP”“实际路径”必须替换，不能原样使用。手机的 `127.0.0.1` 不是电脑。

## 五个页面

| 页面 | 现场用途 |
|---|---|
| 监测 | 当前融合状态、热图预览、雷达与热成像/RGB 各自的线索和时效、最近动态 |
| 感知 | 原生 32×24 温度矩阵、RGB 画面切换；静态姿态与连续动作分开 |
| 助手 | 与 DeepSeek 对话；自动附带当前雷达、热像、YOLO 摘要，可添加当前 RGB 截图 |
| 记录 | 本机事件记录、告警筛选、通过 Android 文件选择器导出 JSON |
| 设备 | 独立地址配置、连接/断开、屏幕常亮、告警振动、演示体验 |

告警优先显示，并保留到电脑端发出 `alarm_reset`。“我已查看”只记录已阅，不解除后端告警。现场状态与告警历史分别处理：消息过期不会使旧状态继续有效，也不会清掉已触发告警。

## 当前接入范围

- 兼容现有雷达服务的状态包、`mode_change`、`alarm_reset`、`paused`、`data_age_ms`。
- 提供 RGB HTTP JPEG/MJPEG 接入，独立热阵列 HTTP JSON 接入，及视觉/融合 WebSocket 消息约定。
- 手机不运行 YOLO、雷达或呼吸模型；ESP32 采集、电脑推理。视觉和融合消息仍需由电脑网关按协议提供，不能只填写一个雷达地址就得到完整多模态结果。
- AI 对话由电脑工作台的 `/ai/chat` 代理 DeepSeek，手机不保存 API Key。对话会附带当前传感器摘要；截图需手动添加后才发送。
- App 不自行判断多传感器时空关联，仅展示有时效的网关融合输出。仅有雷达线索时首页显示“无法判断”，并保留该单路结果。
- 数据超过 5 秒后过期。网关应提供真实源数据年龄；没有 `data_age_ms` 时只能检测“收包后多久”，无法识别重复发送的旧样本。
- 进入后台暂停监测，返回后重连；当前无后台告警、远程指挥、云账号、地图定位、真实电量/温湿度接口。不展示虚构生命指标或电量。
- 当前为项目开发原型，需继续完成头盔实机与网关联调。

## AI 对话配置

对话服务运行在电脑端 `host_action/action_web_server.py`（本仓库根目录下）。手机和网页都只连这台电脑，DeepSeek Key 不写入手机。

1. 设置环境变量 `DEEPSEEK_API_KEY`，或把 Key 写入电脑端 `host_action/.deepseek_key`（已加入 `.gitignore`）。不要提交真实 Key。
2. 电脑端启动工作台；安卓真机需要让服务监听局域网：

```bash
bash /home/violet/esp/Visual_recognition/host_action/网页动作识别.sh --board http://172.20.10.13 --host 0.0.0.0
```

3. 安卓 App 的“设备 → AI 对话 · 电脑工作台”填写 `http://电脑IP:8765`。留空时跟随 YOLO 服务地址。
4. 网页端打开 `http://127.0.0.1:8765/` 或 `http://电脑IP:8765/`，页面底部有“现场助手”面板。

对话内容会发送到 DeepSeek 云端；截图只在你点击“添加现场截图”后随该条消息发送。AI 回复只作辅助，不替代现场判断。

## 在 Android Studio 打开

打开本目录即可，使用 JDK 25（当前 Gradle Daemon 配置）、Gradle 9.5、Android Gradle Plugin 9.3、Android SDK 37（API 37.0）。`minSdk=26`、`targetSdk=35`。Java + Android Views + Material Components，不是网页套壳。

Linux 本机已配置 Android Studio，打开与构建方法见 [Linux 开发与设备接入](Linux开发与设备接入.md)。

`local.properties` 为本机 SDK 路径；换电脑后在 Android Studio 重新选择 SDK。首次在新电脑构建需要下载 Gradle 与 Maven 依赖。

```powershell
.\gradlew.bat assembleDebug lintDebug
.\gradlew.bat testDebugUnitTest
```

输出 `app/build/outputs/apk/debug/app-debug.apk`。调试签名仅用于开发；正式发布需配置自己的签名和发行渠道要求。同一包名更换签名后无法覆盖安装，卸载会丢失本地记录，请先导出。

## 文件导航

- `app/src/main/java/com/yunbo/rescue/MainActivity.java`：原生界面与交互，含“助手”页与对话请求。
- 电脑端 AI 代理与网页对话面板：`../host_action/action_web_server.py`、`../components/BSP/RGB_camera/camera_web.html`。
- `MonitorState.java` / `EvidenceClock.java`：协议校验、源数据时效、告警状态。
- `HelmetConnection.java`：WebSocket、HTTP 热阵列、JPEG/MJPEG；有界输入与系统 TLS 校验。
- `ThermalView.java`：原生矩阵热图，无插值和伪造检测框。
- `EventStore.java`：最近 300 条本机记录。
- `tools/demo_gateway.py`：标准库测试网关，所有数据均标记测试来源。
- `PRODUCT.md` / `DESIGN.md`：项目依据与设计约定。
- `接入协议.md`：雷达、热阵列、YOLO 与 AI 对话的接入格式。

未改动原有雷达后端、训练代码和头盔 STL 文件。手动断开会保持到下一次“保存并连接”。
