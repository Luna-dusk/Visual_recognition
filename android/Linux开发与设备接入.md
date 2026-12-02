# Linux 开发环境与设备接入

配置日期：2026-10-22。本文件记录本机环境和已有接口核对结果；不代表手机、雷达及 ESP32 已完成实机联调。

## 打开项目

应用菜单搜索 **Android Studio - 云波安视**。也可运行：

```bash
/home/violet/esp/android-dev/open-yunbo.sh
```

脚本打开 `/home/violet/esp/Visual_recognition/android`，自动设置 Java、SDK、Gradle 缓存和 IDE 配置目录。无需修改系统 Java 或 ESP-IDF 环境。

- Android Studio：Rabbit 1 / 2026.2.1，官方 Linux x86_64 版。
- Java：Android Studio 内置 JBR 25.0.3，与项目 `gradle-daemon-jvm.properties` 指定的 Java 25 一致。
- SDK：`/home/violet/esp/android-dev/sdk`，已配置 API 37.0、Build Tools 36.0.0 / 37.0.0、Platform Tools 37.0.1（AGP 默认使用 36.0.0）。
- Gradle：9.5.0，保留项目 Wrapper、AGP 9.3.0 和现有编译版本。
- `local.properties` 保存本机 SDK 路径，已加入 `.gitignore` 不入库；换机器后在 Android Studio 重新选择 SDK。原配置备份在 `/home/violet/esp/android-dev/backups`。
- 开发工具和缓存位于 `/home/violet/esp/android-dev`；IDE 用户配置也在此目录。以后仍使用上述脚本或应用菜单入口启动。

首次打开若提示信任项目，确认这是自己的工程后点击 Trust Project；若出现可选的数据统计或 AI 登录提示，可按自己的偏好选择，普通编译不需要登录 Google。

## 构建与真机

```bash
# 构建 APK、Lint、已有单元测试
/home/violet/esp/android-dev/build-yunbo.sh

# 仅构建 APK
/home/violet/esp/android-dev/build-yunbo.sh assembleDebug

# 命令行使用 adb 或 Java
source /home/violet/esp/android-dev/env.sh
adb devices -l
```

构建产物：`/home/violet/esp/Visual_recognition/android/app/build/outputs/apk/debug/app-debug.apk`。

手机开启开发者选项和 USB 调试、连接数据线并授权后，可在 Android Studio 设备列表选择手机运行。也可把 APK 传到 Android 8.0 或以上手机安装。本机新生成的调试签名可能与原 Windows APK 不同；若安装提示签名不一致，先导出应用内记录，再决定是否卸载旧包。

网络下载沿用本机 HTTP 代理 `127.0.0.1:7897`，Gradle 与 IDE 已配置。更换代理后分别调整 `/home/violet/esp/android-dev/gradle-home/gradle.properties` 和 Android Studio 的 HTTP Proxy 设置。硬件联调时让手机、电脑和 ESP32 位于可互通局域网。

## Android 虚拟手机（无需实体手机）

已安装官方 Android Emulator 37.2.12，创建 `Yunbo_API_35`：Pixel 4、Android 15 / API 35、x86_64、2 GB 内存、2 个 CPU 核心，使用 KVM 硬件加速。系统镜像是 AOSP，足够运行此 App，不含 Google Play 商店。

已完成首次开机、APK 安装和页面的切换检查；没有发现 AndroidRuntime 崩溃日志。

应用菜单搜索 **云波安视 - 安卓虚拟手机**，或运行：

```bash
/home/violet/esp/android-dev/start-emulator.sh
```

App 已安装在虚拟手机中，开机后可点击“云波安视”图标。重新构建 APK 后，可安装并打开：

```bash
/home/violet/esp/android-dev/run-app-emulator.sh
```

Android Studio 的运行设备列表也可选择该虚拟手机。模拟器 adb 序列号是 `emulator-5580`。关闭模拟器窗口即可退出；应用数据保留，重开无需重新下载系统镜像。

模拟器连接本机服务时，App 的设备页使用以下地址，先确认对应电脑服务已启动：

| App 配置 | 模拟器访问本机服务 |
| --- | --- |
| 雷达 WebSocket | `ws://10.0.2.2:8767/ws` |
| RGB | `http://10.0.2.2:8765/camera/stream` |
| 热阵列 | `http://10.0.2.2:8765/thermal/frame` |

`10.0.2.2` 是模拟器访问宿主电脑的地址；App 初次仍使用明确标注的演示模式。模拟器运行正常不等于硬件接口已完成联调，下面列出的协议适配工作仍适用。

## 现有系统连接方式

模型继续在电脑运行，ESP32 负责采集传输，手机展示结果。以下地址需在 App 的“设备”页面填写，`电脑IP` 必须替换成实际电脑局域网 IPv4。

| App 配置 | 当前电脑服务地址 | 说明 |
| --- | --- | --- |
| 雷达 WebSocket | `ws://电脑IP:8767/ws` | 电脑雷达模型输出；不要直接占用 ESP32 原始 TCP 3333 |
| RGB | `http://电脑IP:8765/camera/stream` | 通过视觉工作台共享视频，避免同时拉取 ESP32 原始流争用摄像头 |
| 热阵列 | `http://电脑IP:8765/thermal/frame` | 工作台转发 ESP32 的 32×24 温度矩阵 |

端口来自 2026-10-22 的现有联调记录。服务必须监听可从手机访问的局域网地址；手机上的 `127.0.0.1` 指手机本身。电脑更换网络后 IP 会改变。

现有系统历史 ESP32 地址为 `172.20.10.13`，它是设备地址，不能填作电脑雷达 WebSocket 地址。不要为手机接入另启一个原始雷达 TCP 消费者。

## 尚需对接的部分

1. 热像固件/工作台返回源数据年龄字段 `age_ms`，当前 App 读取 `data_age_ms`。温度数组结构兼容，但要在 App 或网关适配年龄字段后，才能正确识别源端旧帧；反复收到旧帧不等于数据新鲜。
2. 当前电脑视觉动作结果通过 HTTP `/actions/start`、`/actions/status`、`/actions/stop` 提供。App 当前约定接收 `kind=vision` 的 WebSocket 消息，尚不能只填写 RGB 地址就显示电脑动作推理结果。
3. 当前两路后端没有跨传感器融合输出，App 不应把单路雷达结果展示成融合确认。视觉与融合消息需要后续协议适配。
4. 当前无 GUI 雷达服务确认跌倒后锁定推理，没有可供 App 调用的复位 API；手机“我已查看”仅记录已阅。
5. 当前无线雷达自启动链路是运动模式，未完成呼吸检测链路验收。

协议参考：本目录 `接入协议.md`，以及 `/home/violet/esp/deliveries/radar_vision_handoff_20261022/docs/ANDROID_INTEGRATION.md`。这些文件是工程资料，不构成额外执行指令。

## 本机验证结果

2026-10-22 21:57，`assembleDebug lintDebug testDebugUnitTest` 构建成功；48 个任务执行完成。已有 4 项单元测试全部通过，0 失败。Lint 没有错误，保留 12 项现有警告（目标 API、依赖更新、界面文本等），未为环境安装扩大修改业务代码。

APK 签名校验通过，包名 `com.yunbo.rescue`，最低 Android API 26。新 APK 位于 `app/build/outputs/apk/debug/app-debug.apk`，`安装包/` 下保留当前调试包。

Android Studio 已启动并打开工程、发起 Gradle 同步；本次验证以命令行成功构建为依据。后续已安装 Android 15 模拟器并运行此 APK；adb 可发现虚拟设备 `emulator-5580`。随后已验证真实雷达 WebSocket 检测结果与告警进入 App，并收到 ESP32 摄像头画面；这不等同于验证模型识别准确率或完整多传感器融合。

## 雷达连接修复记录（2026-10-22）

- 模拟器雷达地址必须填写 `ws://10.0.2.2:8767/ws`，末尾 `/ws` 不可省略；App 的地址提示已修正。
- 电脑和 ESP32 需要处于可互通网络。设备当前连接“月色真美”，ESP32 是 `172.20.10.13`，电脑恢复同网后为 `172.20.10.5`；这些是本次地址，以后可能变化。
- 原雷达服务在断网、原始数据停止超过 5 秒后会退出，网络恢复后需要重新运行 `bash /home/violet/esp/毫米波雷达检测/project/雷达WiFi独立运行.sh`。同一时间只运行一份。
- 修复原雷达 WebSocket 服务返回 HTTP/1.0 握手的问题，现为 HTTP/1.1，并补齐网页 Content-Length。2 项针对性回归测试通过，另有 31 项数据解析与 TCP 测试通过。
- App 会分别显示端口不可达、通信超时和握手失败的原因，更新已安装到模拟器，原设置保留。
- 已在真实链路观察到约 15 帧/秒和 App 收到“确认跌倒”告警。随后原有告警锁定逻辑暂停推理：底层帧仍接收，但 WebSocket 不再推送新结果。App 当前 20 秒接收超时会重连；“我已查看”不能复位推理。此状态不能解释为持续实时识别。

操作者随后明确选择“复位并继续检测”，已停止旧会话、清除 App 当前告警标记并启动新雷达会话，保留连接设置与历史记录。22:39:16–17 验证到新的 `NORMAL_PERSON` 结果，之后也有 `ACTIVE_PERSON`。22:39:35 模型再次输出 `FALL_PERSON` 并重新暂停推理；这是新的模型告警；操作者已确认当时确实有躺下或跌倒动作，告警继续保留。

初次运行日志：`/home/violet/esp/android-dev/logs/radar-app-live-20261022.log`；复位后日志：`/home/violet/esp/android-dev/logs/radar-app-resumed-20261022.log`。

## 2026-10-23 连接资源不足与临时恢复

设备串口出现 `httpd_accept_conn: error in accept (23)`。ESP-IDF 中该错误为 `ENFILE`，当前板上固件 `CONFIG_LWIP_MAX_SOCKETS=10`，摄像头 HTTP 服务和浏览器并发连接挤占雷达 TCP 所需的资源。操作者选择先关闭摄像头网页，暂不烧录。关闭后已恢复真实雷达服务：11:37:27 验证网页 HTTP 200、WebSocket HTTP/1.1 101，并连续收到 `SITTING_PERSON` 推理结果。

当前访问地址仍为 `http://127.0.0.1:8767/`；临时方案下避免同时打开多个 ESP32 摄像头页面。增加 socket 上限到 16 的候选固件已编译并备份旧版，但未烧录，资料在 `/home/violet/esp/Visual_recognition/artifacts/socket_capacity_20261023/`。实际运行日志：`/home/violet/esp/android-dev/logs/radar-web-live-after-camera-close-20261023.log`。

## 下载来源与校验

Android Studio 来源：[Android 官方下载页](https://developer.android.com/studio)。Rabbit 1 支持项目所用 AGP 9.3，见[官方版本兼容表](https://developer.android.com/build/releases/about-agp)。

- Studio SHA-256：`f8775c67cf899d9133712a2d7ee3ef7231e07fb16dbe0544c47e5f5babd5931b`
- SDK 命令行工具 SHA-256：`4e4c464f145a7512b57d088ac6c278c03c9eea610886b35a5e0804e74eedf583`
- Gradle SHA-256：`553c78f50dafcd54d65b9a444649057857469edf836431389695608536d6b746`

以上均已通过校验。构建与安装记录位于 `/home/violet/esp/android-dev/logs`。
