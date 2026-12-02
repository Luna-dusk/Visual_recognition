# OV2640 网页实时预览

适用环境：ESP-IDF 5.4、ESP32-S3-CAM N16R8、OV2640。

同一个预览网页现已增加 MLX90642BCB 热成像来源切换，接线及热成像说明见 [Thermal_imaging/README.md](../Thermal_imaging/README.md)。RGB 的“模式”选项现在称为“画质”，原接口保留。

本模块通过 Wi-Fi 发送摄像头的 JPEG 图片流（MJPEG），电脑浏览器显示实时视角，支持暂停、重新开始、全屏和下载单张照片。拍摄内容不会写入 SD 卡；本阶段实现视频预览，后续可在电脑端加入目标识别。

## 烧录和观看

```bash
cd /home/violet/esp/Visual_recognition
source ./esp-idf-env.sh
idf.py build
idf.py flash monitor
```

如果存在多个串口，用 `idf.py -p /dev/实际串口 flash monitor` 指定。

1. 热点开启 2.4 GHz，电脑和开发板连接同一个局域网。
2. 等待串口输出 `Got IP`、`OV2640 ready` 和 `Preview page: http://.../`。
3. 电脑浏览器打开该 `Preview page` 地址，页面自动开始预览。
4. `保存照片` 下载一张 JPEG 到电脑。建议一次只打开一个视频预览窗口。

接口：

| 地址 | 用途 |
| --- | --- |
| `http://板子IP/` | 预览网页 |
| `http://板子IP:81/stream` | MJPEG 视频流，可供电脑端 OpenCV 等程序读取 |
| `http://板子IP/capture` | JPEG 照片下载 |
| `http://板子IP/status` | 分辨率、实际发送 FPS、帧大小、发送耗时、Wi-Fi 信号和断流计数 |
| `POST http://板子IP/mode?mode=fast` 或 `mode=clear` | 切换流畅 / 清晰模式 |

默认使用流畅模式：320×240、JPEG 质量 18、帧率上限 30 FPS、PSRAM 双缓冲。网页可切换到清晰模式（640×480、JPEG 质量 16），无需重新编译；没有 PSRAM 时仅支持流畅模式。帧率上限不是实测帧率，实际速度取决于 Wi-Fi 和场景。没有可用 PSRAM 时，采集配置降为 320×240、内部 RAM 单缓冲；若 sdkconfig 已要求 PSRAM 而硬件无法初始化，系统会在本模块启动之前报错，应先修正 PSRAM 配置。

## 引脚依据和调整

商品短链接未能读取到商家的原理图；默认采用官方 `espressif/esp32-camera` v2.1.8 示例 `camera_pinout.h` 的 `BOARD_ESP32S3_GOOUUU` 映射，适用于常见 N16R8 ESP32-S3-CAM 板型。实际 PCB 是否完全匹配仍需实机采图确认。

引脚集中在 `camera_pins.h`，无需改驱动库或 managed_components。

| 摄像头信号 | GPIO |
| --- | --- |
| XCLK | 15 |
| SIOD / SDA | 4 |
| SIOC / SCL | 5 |
| D0..D7 / Y2..Y9 | 11、9、8、10、12、18、17、16 |
| VSYNC | 6 |
| HREF | 7 |
| PCLK | 13 |
| PWDN / RESET | -1（无独立 GPIO 控制） |

摄像头的 Y2..Y9 是数据位标号，不是排线座的引脚序号。若商家原理图明确给出其他接法，按原理图修改上述 GPIO。不要把旧 ESP32 AI-Thinker 的引脚表用于 ESP32-S3。

画面反向时可修改 `RGB_CAM_HMIRROR` 和 `RGB_CAM_VFLIP`；JPEG 质量和帧率上限也在此头文件中。默认 HTTP 端口为 80 和 81，前端目前使用 81 作为视频端口；修改端口时同步修改网页脚本。

## 启动与数据流

`app_main` 创建 Wi-Fi 任务，阻塞等待获得 IP，然后调用 `rgb_camera_start()`；主任务可以返回，Wi-Fi 和 HTTP 任务继续运行。Wi-Fi 事件组在任务创建之前分配，避免启动时读取未创建的句柄。

`rgb_camera_start()` 初始化摄像头、核对 OV2640 传感器 PID、验证第一帧，再分别启动网页服务器（80）和视频服务器（81）。两个服务器分开，避免长时间视频请求阻塞网页和拍照。

采集仍使用 `CAMERA_GRAB_LATEST` 双缓冲，只复制当前帧用于发送，不建立应用层历史帧队列。取帧、复制后立即调用 `esp_camera_fb_return()`，并释放摄像头互斥锁，再进行网络发送；拍照也使用独立的临时副本。这样慢速网络不会占着驱动缓冲，模式切换时也没有未归还的驱动帧。

PSRAM 下每个 JPEG 缓冲增加到 192 KiB，发送副本为 192 KiB 加 160 字节头部空间。原驱动的自动 VGA JPEG 容量为 640×480÷5 = 61,440 字节；复杂场景可能超过容量并产生 `FB-OVF`，增大缓冲只增加容量，不会主动增大图像。启动时按 VGA 分配，再切到 QVGA，因此切换清晰模式无需重新分配驱动缓冲。内部 RAM 后备容量为 32 KiB，单缓冲。

视频连接启用 `TCP_NODELAY`。发送使用 5 秒 socket 等待超时：一次写操作长时间没有进展时才关闭连接，允许一张大 JPEG 在多次部分写入中完整传输，整帧耗时超过 750 ms 不再被主动截断。也不再对断开的连接设置强制 RST / `SO_LINGER=0`。

网页只在图像报错或发送进度连续 15 秒未更新时重连；重连时直接替换视频地址，不先清空 `img.src`。手动暂停仍会关闭连接。5 秒是一次阻塞写的等待限制，15 秒是页面的无进度检测阈值，都不代表端到端显示延迟或承诺画面绝不会黑屏。

此前版本的 750 ms 整帧期限过短：用户在清晰模式下实测 JPEG 约 20～25 KB，发送耗时达到 763 / 800 ms 时连续出现 `Stream send failed` 与断开重连。这确认了本次回归的触发路径。移除该期限后，应复测同样的大幅晃动场景，确认不会仅因发送较慢就断流。

页面每秒更新发送 FPS、JPEG 大小、发送耗时和 RSSI，串口每两秒输出 `Stream: ... FPS, JPEG=... bytes, send=... ms, capture_age=... ms, kbps=..., internal_free=...`。`kbps` 是该窗口内成功交给 TCP 的 JPEG 载荷速率（十进制千比特/秒），`internal_free` 是当前内部 8 位 RAM 可用字节数。`/status` 另有 `send_kbps`、`tcp_send_buffer`、`internal_free`。这些指标反映 ESP 采集及交给 TCP 的情况，不是浏览器显示帧率或端到端延迟。`/status` 的 `errors` 包括用户暂停造成的连接关闭。每一帧发送后至少阻塞一个系统 tick，避免空闲任务看门狗超时。

## 浏览器传输优化与测速

当前继续使用浏览器直接播放的 HTTP/MJPEG。参考官方代码做了两项调整：

- 项目 `sdkconfig` 的 `CONFIG_LWIP_TCP_SND_BUF_DEFAULT` 从 5760 增加到 32768 字节。ESP-IDF 5.4 官方 S3 iperf 配置使用 65535 字节；这里取 32 KiB，先验证较小的 TCP 发送缓冲是否限制了吞吐。它允许更多在途数据，不会提高 Wi-Fi 物理速率。缓冲装满时，每个 TCP 连接可排队的载荷上限比原来增加 26,008 字节，并有额外元数据开销；实际内存随数据分配。排队空间增加也可能增加等待显示的时间，需要实测。
- 每帧的 multipart 边界、头部和 JPEG 合为一次 `httpd_resp_send_chunk()`。头部利用发送缓冲的 160 字节预留空间，不再复制 JPEG；与原先三次调用的 multipart 内容相同，减少 HTTP 分块封装及小段写入。底层仍可能发生多次部分写入。

PSRAM DMA、摄像头核心分配、分辨率、压缩质量和 Wi-Fi 缓冲配置沿用原值，便于对比。仍允许慢速的大帧完整发完，未恢复 750 ms 整帧期限。

电脑接收端工具 `tools/camera_benchmark.py` 仅依赖 Python 标准库，统计完整接收 JPEG 的 FPS、Mbps 和两帧完成接收的时间间隔（中位数、95 百分位、最大值），不解码图像。正常预览仍然使用浏览器。

先在网页选择要测试的模式，再按暂停，等待串口显示视频连接断开。然后运行（替换实际 IP）：

```bash
cd /home/violet/esp/Visual_recognition
/usr/bin/python3 tools/camera_benchmark.py http://192.168.1.123:81/stream --seconds 30
```

一次只运行一个视频客户端，测速时不要同时开启浏览器视频；测速结束后再点网页开始。总平均包含连接建立、首帧和发生故障前的等待；测试时长在两帧之间检查，遇到阻塞可能延长到 socket 超时。Mbps 仅计算 JPEG 载荷，不含 HTTP/TCP/Wi-Fi 开销；帧间隔不是拍摄到显示的延迟。

建议先用已烧录的旧固件运行一次，再烧录本次固件，以同一模式、场景、运动幅度、位置和网络重复测试。比较电脑实际收到的 FPS、Mbps 和 p95/max 接收间隔，并观察内部 RAM 是否足够。仅 ESP 的 `send` 时间缩短或 `kbps` 提高不足以证明观看更流畅。软件检查：`/usr/bin/python3 -m unittest discover -s tools`。

参考项目与适用范围：

- [Espressif CameraWebServer](https://github.com/espressif/arduino-esp32/blob/master/libraries/ESP32/examples/Camera/CameraWebServer/app_httpd.cpp)：原生浏览器的 HTTP/MJPEG 路径，也是本项目保留的协议。
- [ESP-IDF 5.4 S3 iperf 配置](https://github.com/espressif/esp-idf/blob/v5.4/examples/wifi/iperf/sdkconfig.defaults.esp32s3)：扩大 TCP 和 Wi-Fi 缓冲以测试吞吐。没有直接照搬全部参数，摄像头也需要内部 RAM。
- [esp32cam-rtsp](https://github.com/rzeldent/esp32cam-rtsp)：提供 RTP/UDP 或 TCP 传输；其 RTSP 地址不能直接交给普通浏览器的图像标签播放。
- [esp32-cam-fpv](https://github.com/jeanlemotan/esp32-cam-fpv)：修改驱动并使用 Wi-Fi 原始包、FEC 和专用接收端。其低延迟方案需要不同的接收架构。

这些项目说明可优化传输路径，但不构成当前板子能达到某个 FPS 的保证。本次仍需重新烧录、实机对照。

## 实机判断标准

- 采图成功：出现 `OV2640 ready: 320x240 JPEG`，网页画面连续变化。
- 网络成功：出现 `Got IP`；电脑能访问页面。
- 缓冲归还正确：多次暂停、重新开始仍能持续显示；下载照片后视频仍继续。
- 调度正常：持续观看至少一分钟，没有 `task_wdt` 错误。

若出现 `Camera init failed`，检查排线方向、接触、传感器供电和 `camera_pins.h`；若首帧失败，重点检查 D0..D7、VSYNC、HREF、PCLK。若网页无法访问，检查热点是否启用客户端隔离/设备互访限制；也可把电脑和板子接入同一台路由器。

参考：
- https://github.com/espressif/esp32-camera/tree/v2.1.8
- 官方 pinout 文件：项目 `managed_components/espressif__esp32-camera/examples/camera_example/main/camera_pinout.h`

优化后的实机对照：只打开一个预览窗口，在同一网络中分别测试流畅 / 清晰模式，先静止再快速晃动；比较页面 FPS、KB/帧、发送耗时，检查串口是否有 `FB-OVF`、`Stream send failed`、`Frame capture failed` 或 Wi-Fi 断开。连续预览一分钟并重复暂停 / 开始、切换模式、保存照片，验证不触发看门狗。若仍卡顿，提供卡顿前后几行 `Stream:` 及错误日志即可定位，不需要提供 Wi-Fi 密码。

构建与软件测试不能替代上述实机对照。当前用户已验证原版可以采图，优化版仍需重新烧录后验证。
