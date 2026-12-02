# RGB 七类动作识别 + 热成像人员存在判断：新会话交接

更新时间：**2026-10-19 14:13，Asia/Shanghai**。本文件面向完全没有聊天上下文的新会话。

最近补充：**2026-10-20，用户授权继续完整链路。ESP已烧录uart_tcp_final，雷达通过J5.13→GPIO21→Wi-Fi TCP3333进入电脑模型。USB/TCP对照100帧、336点、860480字节及SHA256完全相同，错误0；31项传输回归通过。雷达监控台http://127.0.0.1:8767/，RGB/YOLO工作台http://127.0.0.1:8765/均已打开并运行。最新状态以第23节为准。**

## 1. 先读这一页：当前结论

我们正在做 ESP32 采集、电脑识别的人员动作系统。RGB 识别七类动作，热成像只判断有人/无人。当前公开数据的下载、全量登记、本轮技术审核、两组 RGB 续训和热成像二分类训练均已结束。**没有训练或审核进程正在后台运行，也没有达到 RGB 验收目标。**

| 项目 | 已核实的最终状态 |
|---|---|
| 七类 RGB 验收目标 | 总体准确率 ≥95%，七类各自召回率 ≥90%；漏识别和“不确定”均计错 |
| 当前选中 RGB 模型 | 旧模型 `linear_focal0_seed73`；新续训未超过旧模型的验证集选模标准 |
| 七类 RGB 测试准确率 | **289/685 = 42.19%**，目标未达成 |
| 本轮待审核素材 | **21,942/21,942** 已完成技术审核，21,937 可解码，5 项失败 |
| 语义/标签审核 | 技术通过不代表标签已核实；大量素材仍处于语义待审，不能全部直接投入训练 |
| 本轮新增训练输入 | 从已有 POLAR 训练分组筛出的 **12,729 张人物静态裁剪图**；未强行纳入不可靠新视频 |
| 热成像二分类 | 公开室内原始温度数据测试 **98.80%**，有人召回 **98.57%**；未通过真实部署验收 |
| 本机资源 | 16GB 内存，RTX 4060 Laptop GPU，显存 8188MiB；14:08 磁盘余量约 52.15GiB |
| 最后进程检查 | 14:13 在宿主机检查三项 worker，均已退出；GPU 仅占 15MiB（瞬时利用率13%，不能据此判断训练存在） |
| 两分钟自动检查 | 旧 heartbeat `automation` 已暂停；不要为完成旧批次而重新启用 |

**新会话不要直接再次运行已完成的旧脚本，或从旧 worker JSON 中看见 PID 就认定还在训练。先看最终结果，针对瓶颈设计新的实验。**

## 2. 用户要什么，以及已有授权边界

用户已跑通 ESP32 摄像头和温度传感器，最终用于 RGB 动作识别，并通过热成像辅助判断火灾场景是否有人。用户已确认：

- **ESP32 负责采集，电脑负责识别和训练**；当前不要求把神经网络塞进 ESP32。
- 七类为：`standing` 站立、`walking` 走路、`running` 跑步、`fall_event` 摔倒事件、`prone` 趴下静止、`squatting` 蹲下、`curled_up` 蜷缩。
- `curled_up` 的准确含义是 **“蜷缩身体、手放腹部”**，不是健身卷腹，也不是任意侧卧或睡觉。
- 后来将目标提高至总体 ≥95%、各类召回 ≥90%，不确定和漏识别继续计错。不得剔除困难类别来宣称达标。
- 当前阶段明确选择 **“先只推进公开数据训练”**。本地实拍、AI 图片可以登记和检查，不能悄悄变成公开基准测试数据。暂不要反复要求用户另拍视频。
- 最新热成像范围：**仅 `person` / `no_person`，不做热成像动作分类**。
- 用户希望脚本独立后台下载、审核、训练，结束后集中分析，节省额度；不要长时间持续推理、秒级轮询聊天或无限重复相同训练。
- 保留旧素材、模型、缓存、结果，不因为“已经训练过”就删除。当前没有清理授权。
- 固定原验证/测试来源、标签、时间段、人物/录像分组与分母。按验证集选模型，不能看测试错误反复调参、改测试标签或删失败样本刷分。

正式目标记录：
`/home/violet/esp/Visual_recognition/host_action/data/runs/acceptance_20261017.json`

## 3. 项目位置、环境与固件关系

- 项目根目录：`/home/violet/esp/Visual_recognition`
- 训练目录：`/home/violet/esp/Visual_recognition/host_action`
- 正确 Python：**`/home/violet/miniconda3/bin/python`**。不要直接改用系统 Python。
- 本地素材：`/home/violet/桌面/yolo素材文件`，有站立、走路、跑步、摔倒、趴下静止、蹲下、卷腹、坐下、弯腰和 AI生成素材等目录。
- 硬件：ESP32-S3、OV2640 RGB、**MLX90642BCB** 热成像。
- 用户最后提供的网页地址：`http://172.20.10.13/`，这是历史地址，**本次未复测连通**。更早的 `192.168.1.123` 不要当实际地址。
- 最近机器学习工作没有改固件或烧录。固件历史有 continuous +16Hz、400kHz I²C 的修改；是否已经烧录、实机帧率和长期完整性必须重新读设备状态确认，不能只看历史编译成功记录。
- 原始固件交接文档已逐字归档：
  `/home/violet/esp/Visual_recognition/docs/handoff_archive/HANDOFF_firmware_before_20261019.md`
  包含引脚、接口、构建和历次修复细节。本文件负责当前机器学习任务；不要把归档中的历史“下一步烧录”误当本次新指令。

## 4. 目前完成了哪些事情

### 4.1 公开素材收集、登记与保护分组

公开数据分布在：
`/home/violet/esp/Visual_recognition/host_action/data/external/`

主要子目录包括 `astime`、`darkact`、`expansion_20261017`、`expansion_20261018`、`hmdb51`、`mlx90640`、`new_sources`、`urfall`、`xrf55`。用户先前下载的一部分素材位于 `new_sources`，也已列入全量登记。

全量队列：
`/home/violet/esp/Visual_recognition/host_action/data/runs/all_materials_queue_20261019/`

- 登记 **84,311 个物理文件**，不是84,311条独立动作样本。包含序列帧、成对 RGB/热成像、预览、压缩包和重复入口。
- `material_queue.jsonl`：完整登记，约44MB；不要整个打印进聊天。
- `review_queue.jsonl`：待技术/语义审核任务，共21,942项。
- `summary.json`：登记时的统计快照；不是实时进度。
- `training_queue.json`、`runtime.json`：调度快照。**目前仍有旧字段写 technical_audit=running，已落后于最终完成文件。不要据此重启任务。**
- `sequence_sources.json`：URfall 等70个序列目录入口，不要因为没有单一 MP4 就判缺失。
- 原登记待审分布：RGB 9,476，热成像12,397，本地/合成69；其余已有训练、受保护验证测试、序列帧、旧排除和归档分别登记。
- 生成脚本：`/home/violet/esp/Visual_recognition/host_action/queue_all_materials_20261019.py`，只登记，不自动证明标签正确。没有新增文件时不必重扫。

旧下载批次 `expansion_20261018` 原计划2,357项；2,354正常，3项发布者仓库内原始内容就不是有效MP4。清单仍写 download_incomplete，**不是需要无限重试的网络故障**。三项为 SPHAR 的：

- `videos/running/ucarg_person01_02_ground_jogging.mp4`
- `videos/walking/ucarg_person07_01_aerial_carrying.mp4`
- `videos/walking/ucarg_person07_01_ground_carrying.mp4`

已重试并核对固定提交 `6f2be47ef810865c1a15595d976e15169a0df4a1` 的 Git blob。见该目录的 `excluded_downloads.json` 和 `rejected_downloads/first_attempt/`。不要覆盖原始失败证据。

### 4.2 最新全量技术审核：确实结束

权威结果：
`/home/violet/esp/Visual_recognition/host_action/data/runs/all_materials_training_20261019/technical_completion.json`

2026-10-19 **12:06:10 +08:00** 结束，21,942处理完，21,937通过中间帧/图片解码，5失败。此检查只证明当前工具能读取，并不证明全片完好、有人、动作标签或时间段正确。

失败5段都在 `/home/violet/桌面/yolo素材文件/弯腰/`：

```text
19ec0cbb7ca372be9eabc04eda3e75a9.mp4
505f735ccec6212ffd472ed09698d62f.mp4
766fbc3155f181fed05fb94886c874a0.mp4
258d9cc1febfca0b686de6f2e9a295ae.mp4
97cd01e95b70dffba08b94ffa9785423.mp4
```

错误均为 `Midpoint frame could not be decoded`。不能直接认定原视频损坏，可能是编解码后端/元数据问题。若后续需要本地素材，单独诊断这5段并保留原件，不重跑全部21,942项。

逐文件记录位于：
`/home/violet/esp/Visual_recognition/host_action/data/runs/all_materials_training_20261019/technical_records/`

**关键已解决事故**：初次环境没有 `ffprobe`，曾将16,709段误记为失败。已使用任务内工具修复环境，仅重试这些环境失败，复用5,233条成功图片记录。旧错误结果留在 `technical_environment_failures/`，旧总表叫 `technical_completion_environment_failure.json` / `technical_status_environment_failure.json`。最终统计必须读不带 environment_failure 的文件。

### 4.3 最新全量 RGB 审核、特征与续训：结束但未提高

运行目录：
`/home/violet/esp/Visual_recognition/host_action/data/runs/all_materials_training_20261019/`

2026-10-19 **11:52:14 +08:00** 结束。

- 暗光 DarkAct 643段候选经过自动姿态/时间段筛选，本轮全部排除；无法可靠看到兼容动作，不强行纳入。
- 从 POLAR 原有 **train 分组**中的12,742张源图生成12,729个人物裁剪；13个框过小被排除。含显式静态类别和部分标签，不把静态图伪装为跑步/摔倒视频。
- `admission_summary.json` 的 excluded643、deferred21299 表示本轮语义处理状态；**21,937技术通过不等于21,937训练准入**。
- 训练输入目录：`/home/violet/esp/Visual_recognition/host_action/data/prepared/all_materials_rgb_20261019/`
- `features.npy` 共 **31,250×6,592 float16**；复用18,521行旧缓存，提取12,729行新静态特征。验证/测试与原始基准保持一致。
- 两组有限试验：`linear_all_new10_seed42` 实际7轮、`linear_all_new25_seed73` 实际10轮后早停；参数上限40轮不是还欠30多轮待跑。
- 使用验证集选模键（包含受支持类别最低约束）比较，均没有优于旧模型。新试验的最高总体验证准确率并不是唯一选择依据。
- `summary.json` 最终保留旧模型，`completion.json` 写 `target_met=false`。已完成不等于已达标。

### 4.4 历次 RGB 尝试，避免重复无效方向

运行均位于 `/home/violet/esp/Visual_recognition/host_action/data/runs/`：

| 实验目录 | 结果/意义 |
|---|---|
| `public_refinement_20261017` | 当前仍被选中的旧最佳，七类42.19% |
| `expanded_rgb_video_20261018` | 40个人工核实来源/52个时间段，测试247/685=36.06% |
| `overnight_expansion_20261018` | 整批筛选，40人工+719自动弱标注=759新增来源/800时间段，224/685=32.70% |
| `balanced_expansion_20261019` | 4组来源/类别均衡、新数据占比10%/25%的续训，仍保留旧最佳 |
| `joint_expansion_20261019` | 2组时序模块/TSM末层联合微调，仍保留旧最佳 |
| `all_materials_training_20261019` | 新增12,729静态裁剪，2组续训，无提升 |

更多弱标注和重复训练已经没有带来改进；不能承诺再堆轮次就会到95%。

## 5. 当前 RGB 模型、指标和冻结基准

当前权重：
**`/home/violet/esp/Visual_recognition/host_action/data/runs/public_refinement_20261017/linear_focal0_seed73/best.pt`**

模型架构 `rgb_tsm_feature_head`：冻结 TSM ResNet50 的6,144维特征，加 YOLO26n-cls 编码器/GRU 的448维，融合6,592维后分类。8帧、6Hz、224输入；确定性平方根增亮、上下时间戳遮罩、等比例方形填充。它是离线时序模型，不是已经验证的多人逐人实时检测系统。

加载接口：`public_refinement.load_any_video_model(path, device)`。
文件在 `/home/violet/esp/Visual_recognition/host_action/public_refinement.py`。

**主 checkpoint 依赖下面两个编码器权重，不能只留主文件就删旧目录：**

1. `/home/violet/esp/Visual_recognition/host_action/data/runs/rgb_video_20261017/finetuned_gru/best.pt`
   SHA256：`ee53430223deead0133afee37790be16b7056e51f5cd92d95ef1b7a369ddae14`
2. `/home/violet/esp/Visual_recognition/host_action/data/runs/tsm_transfer_20261017/finetuned_tsm/best.pt`
   SHA256：`455188efdbf07400a6a708e02bc8523ab7abfdff84c7ed7e5a67e9829590f1b3`

### 固定测试集上的七类结果

| 类别 | 测试支持数 | 召回率 |
|---|---:|---:|
| 站立 standing | 139 | 41.73% |
| 走路 walking | 220 | 69.55% |
| 跑步 running | 167 | 22.75% |
| 摔倒 fall_event | 20 | 90.00% |
| 趴下静止 prone | 3 | 100.00% |
| 蹲下 squatting | 135 | 13.33% |
| 蜷缩 curled_up | 1 | 100.00% |

七类总体 **289/685=42.19%**。prone只有3条、curled_up只有1条测试样本，100%不能证明泛化；**curled_up 验证集支持数为0**，无法验证该类阈值或独立泛化。训练中细分 prone、curled_up 的样本也各仅2条。

内部共13类：standing、sitting、squatting、bending、prone、curled_up、lying_other、walking、running、fall_event、sitting_down、standing_up、background。目标样本被预测成辅助类也计错。

- 原基准 train 3,882段、val772段、test949段。
- test949中，细类可评900段、七类目标685段；全细类357/900=39.67%。**不要换分母混报。**
- 读指标：`/home/violet/esp/Visual_recognition/host_action/data/runs/public_refinement_20261017/test_metrics.json`。
- 原始来源/片段/冻结记录：`/home/violet/esp/Visual_recognition/host_action/data/prepared/rgb_video_20261017/` 下 `source_manifest.json`、`segments.json`、`audit.json`。
- 冻结测试审计 SHA：`1b226db5cfe5025a1eff6c9b9476569a42fa68f5298cc403b3a9c9653c35036f`。

另有独立 POLAR **九类静态检测**模型：
`/home/violet/esp/Visual_recognition/host_action/data/runs/polar_full_20261017/small_640/weights/best.pt`
其静态人物级、含漏检准确率85.38%，**不是本任务七类时序准确率**。POLAR完整35,081张，train20,993、val7,023、test7,065；`polar_boxes_20261017` 是旧的受限子集，不能冒充完整训练集。

## 6. 热成像：有人/无人基线已经训练完成

脚本：`/home/violet/esp/Visual_recognition/host_action/train_thermal_presence_20261019.py`

结果：`/home/violet/esp/Visual_recognition/host_action/data/runs/thermal_presence_20261019/summary.json`

权重：`/home/violet/esp/Visual_recognition/host_action/data/runs/thermal_presence_20261019/best.pt`

- 原始数据：`/home/violet/esp/Visual_recognition/host_action/data/external/mlx90640/extracted/`，原始3,108帧。
- 使用原生24×32温度矩阵，2通道（仅训练集拟合的绝对温度标准化、相对本帧中位数），CNN架构 `native_thermal_presence_cnn_v1`。
- 占用标签来自发布者 JSON 的 `left[0] OR right[0]`，不是按文件夹名或姿态位猜。
- 每个记录按时间60/20/20分组，边界±10秒隔离，原始重复帧优先保留在留出集，避免相邻帧随机泄漏。
- 保留2,953帧：train1,831（无人944/有人887）、val537（303/234）、test585（306/279）。155帧隔离/去重记录保留。
- 异常/非有限温度、坏点557及越界温度用训练集像素中位数修复，参数随 checkpoint 保存；推理要复用同一预处理。
- 最多60轮，实际13轮早停，最佳第5轮。11:38:41结束。
- test准确率 **578/585=98.8034%**；有人召回 **275/279=98.5663%**，无人召回 **303/306=99.0196%**。
- 混淆矩阵行真实/列预测，顺序无人、有人：`[[303,3],[4,275]]`。
- 模型构造/预处理可读脚本中的 `build_network()` / `preprocess()`；阈值0.5。

**限制**：公开数据来自 MLX90640，实际设备 MLX90642；单室内环境、记录内时间隔离，不是跨房间/跨人物独立验证。没有火灾、烟雾、高温空场或ESP32实机验收，`deployment_acceptance_passed=false`。不能把98.8%说成火灾中发现人的成功率。DarkAct渲染热视频不是原始摄氏度矩阵，不能混作同一温度输入。尚未完成实时热成像模型接入与RGB融合验收。

## 7. 真实阻碍在哪里

1. **语义与时间阶段不可靠**：深蹲循环有站立和弯腰阶段；睡觉/躺卧不是摔倒，也不能直接细分趴下或手捂腹蜷缩。技术可解码解决不了这些标签问题。
2. **动作混淆很大**：当前测试诊断出现 running→walking94段、squatting→standing92段、standing→walking75段。它提示需要检查时间窗、人体区域、运动信息和训练来源；不是要求沿着测试错误直接调参。后续先在验证集复核类似问题。
3. **关键小类支持不足**：prone、curled_up 独立训练/验证人物太少，特别是 curled_up 验证为0。普通 lying/sleeping 不能补成用户定义的细类。
4. **领域差异**：公开视频、清晰静态图片、暗光救援视频和ESP32实拍不同。公开分数不能替代部署评估。
5. **自动审核仍有限**：本轮21,299条语义暂缓并非已可用样本；暗光检测不到人不等于没有人。
6. **当前分数不是训练没跑完**：多组有限试验已结束，原来的“两分钟监视直到训练开始”任务已经过时。

## 8. 绝对不要再踩的坑

### 数据与评价

- 不把“技术审核通过”“弱标注通过”“人工语义核实”“训练准入”“验收达标”混成一个状态。
- 不把 SPHAR Lying 当 fall_event；不把 sleeping 当 prone/curled_up；不把 neutral 当 standing；不把整段深蹲循环所有帧都标 squatting。
- 静态 AI 关键帧可以辅助静态姿态训练，不能证明动态跑步/摔倒识别能力。不得放入真实验收集。
- 同源视频帧、URfall两相机、RGB和热成像配对、压缩包解包别名不能跨训练和测试；物理文件数不等于独立来源数。
- 不丢弃漏识别、不确定或困难类别。类支持数0应记不可验收，而不是通过。
- 缓存复用要验证原始片段前缀、来源分组、输入文件SHA及编码器SHA，不能只比形状。
- 不删旧训练素材和依赖权重。重复训练仍可能需要重采样、复核标签、特征缓存重建。
- 不混报静态85.38%、七类42.19%、热成像98.80%；少量稀有类100%也不能视作可靠。

### 解码、环境与安全加载

- 默认 PATH 没有系统 ffprobe/ffmpeg，曾造成16,709项环境假失败。现有任务内工具在：
  `/home/violet/esp/Visual_recognition/host_action/.deps/media_audit_bin/`
- 其中 `ffprobe` 是 **OpenCV 元数据 JSON 适配器，不是真实官方 ffprobe 二进制**。`ffmpeg` 链接已有打包程序：
  `/home/violet/esp/Visual_recognition/host_action/.deps/merged_video_decode/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2`
- 重启技术审核时给子进程 PATH 前置该工具目录，设置 OPENBLAS_NUM_THREADS/OMP_NUM_THREADS/MKL_NUM_THREADS=1。先小样本实际解码，不要再空跑两万条。
- `technical_tooling.json` 保存修复及复用记录。失败先判断工具环境，再诊断媒体本身。
- 公共数据的 joblib/pickle **不能直接 joblib.load 或普通 pickle.load**。热成像脚本的 PlainDataOnly 禁止全部 find_class，仅接受基础列表/字典/标量；不要绕过该限制。
- 不执行下载数据集自带的未知代码；压缩包解包要防止越界路径。

### 训练进程与代码

- 宿主机后台任务在沙箱中可能不可见；沙箱查不到 `/proc/PID` 或GPU不等于进程崩溃。必要时申请宿主机只读核对。
- worker JSON 的 PID 是历史记录，PID也会复用，检查 `/proc/PID/cmdline` 是否匹配脚本和参数；不要盲目 kill。
- GPU统一锁：`/home/violet/esp/Visual_recognition/host_action/data/runs/gpu_training.lock`。后台使用独立会话、stdin=DEVNULL、stdout/stderr写日志并记录PID，禁止双重启动。
- 已启动实验会固定代码/计划/输入SHA；**不要边训练边改脚本、清单或缓存**。新方法用新运行目录，不覆盖旧结果。
- 联合训练曾遇到 cuDNN RNN eval 模式无法反传：RefinedVideoNet.train 会把编码器置 eval，需要联合训练显式 `model.encoders.gru.temporal.train(True)`，保持BN冻结，验证时再eval。修复见 `run_joint_expansion_20261019.py`。
- 联合实验权重架构 `joint_rgb_tsm_feature_head` 用 `run_joint_expansion_20261019.load_joint_model`，不能默认所有推理脚本都支持。当前最佳的普通融合架构可用标准加载器。
- 旧特征前缀18,521行、步长2时，`position % 100 == 0` 可能长期不打印；没有新日志不等于卡死。查看器会估算连续已写特征行数，这只是进度估计。新实验可改间隔计数；不要改进行中的哈希保护代码。
- 已备齐数据和权重后的训练无需网络。下载只重试未完成项，已证实发布者坏文件不要无限重试。
- 不要因为本任务涉及ESP32就改引脚或烧固件。

## 9. 新会话可直接使用的检查入口

### 实时进度工具

```bash
bash /home/violet/esp/Visual_recognition/host_action/查看训练进度.sh
```

一次性快照：

```bash
bash /home/violet/esp/Visual_recognition/host_action/查看训练进度.sh --once
```

查看器为 `watch_training_progress.py`，支持 `--json`、`--no-gpu`、`--refresh`、`--run-dir`、`--worker`。Ctrl+C只结束查看器。读取最新worker、最终汇总、技术完成记录和热成像结果。当前应该显示本轮已结束。

### 最小事实来源

```text
/home/violet/esp/Visual_recognition/host_action/data/runs/all_materials_training_20261019/summary.json
/home/violet/esp/Visual_recognition/host_action/data/runs/all_materials_training_20261019/completion.json
/home/violet/esp/Visual_recognition/host_action/data/runs/all_materials_training_20261019/technical_completion.json
/home/violet/esp/Visual_recognition/host_action/data/runs/thermal_presence_20261019/summary.json
```

后台元数据与日志（PID均已在14:13核实退出）：

| 任务 | JSON / 日志（都在 host_action/data/runs 下） | 历史PID |
|---|---|---:|
| RGB全量监督 | `all_materials_worker.json` / `all_materials_worker.log` | 1472003 |
| 技术审核修复后 | `all_materials_technical_worker.json` / `all_materials_technical_worker.log` | 1514507 |
| 热成像二分类 | `thermal_presence_worker.json` / `thermal_presence_worker.log` | 1464895 |

初次失败技术worker PID1472002已保留在initial记录和旧runtime中，不能误当当前进程。

现有核心脚本，均在 `/home/violet/esp/Visual_recognition/host_action/`：

- `run_all_materials_20261019.py`：默认审核准入+静态裁剪+缓存+有限续训；`--technical`技术审核；`--smoke`小样本。旧运行已完成，不能靠重新执行旧路径得到新实验。
- `run_balanced_expansion_20261019.py`：`train(data_dir=None, reuse_dir=None, extra_inventory=None)`，有来源/类别均衡、特征前缀/SHA检查。
- `run_joint_expansion_20261019.py`：时序模块/编码器联合训练和专用加载。
- `expanded_rgb_video_20261018.py`：旧批次准入格式及原下载坏项显式豁免验证。
- `public_refinement.py`、`rgb_video_pipeline.py`、`tsm_video.py`：模型、视频准备和编码器。
- `train_thermal_presence_20261019.py`：热成像原生温度二分类。
- `predict_tracked_actions.py`：用标准视频模型加载；默认寻找 public_refinement/tsm_transfer/rgb_video 汇总，**不自动选最新 all_materials 汇总**。目前最佳恰好仍为旧模型；未来新模型需显式 `--video-weights` 并核实架构。

之前15项 `test_public_refinement` / `test_rgb_video_pipeline` 单元测试通过，GPU静态裁剪→8帧→融合6592维烟测通过，热成像不安全pickle拒绝/非有限值修复检查通过。本次交接没有修改模型代码，无需为文档再训练。

## 10. 下一步计划（待执行，不要写成已完成）

1. **先确认本文件和最终JSON**。当前所有任务已结束。不要启动过时的下载监控；旧自动任务配置 `/home/violet/.codex/automations/automation/automation.toml` 的 `automation` 为PAUSED。
2. **先提高标签和时间段质量**。在验证集检查站立/走路、跑步/走路、深蹲/直立的混淆及训练来源，审查预览和动作区间。原验证/测试一律冻结；若确认历史基准存在标签问题，应记录证据并另建版本化基准，不能覆盖旧结果或混报改善。
3. **补真正稀缺的细分姿态公开来源**，尤其手放腹部的蜷缩及明确趴下，保证独立人物验证覆盖。找不到就说明当前公开数据约束，不把任意lying补成这两类。用户尚未恢复实拍采集范围。
4. **根据验证结果设计有信息增量的模型实验**，例如按人物跟踪裁剪、时间窗对齐、速度/光流等运动输入；这些只是候选方向，尚未证明有效。不要继续机械重复同样弱标注加静态图的实验。
5. **热成像仅推进人员存在**：后续接入MLX90642原生温度流和同一预处理，再做跨房间/人物及高温空场与有人场景的独立验证。当前公开室内高分不能代替该验收。
6. 新实验必须新运行目录，有限预设试验、先小样本烟测、GPU锁、PID日志、空间检查（现有脚本保留12GiB余量）、异常可恢复、完成后集中分析。已授权用户目标内可自主推进，不必每个可逆步骤反复确认，但不能承诺一定达到95%/90%。
7. 5段本地弯腰解码失败只在需要本地素材时单独处理；21,299条暂缓语义审核要有明确标签/区间及泄漏审计才能准入。不要为“所有素材进队列”而把全部素材无条件打上训练标签。

## 11. 历史资料及本次交接范围

其他说明文档：

- `/home/violet/esp/Visual_recognition/host_action/全量审核与训练_20261019.md`
- `/home/violet/esp/Visual_recognition/host_action/均衡续训_20261019.md`
- `/home/violet/esp/Visual_recognition/host_action/夜间全量队列_20261018.md`
- `/home/violet/esp/Visual_recognition/docs/handoff_archive/HANDOFF_firmware_before_20261019.md`

这些资料和队列runtime可能停留在更早时刻；发生冲突时以新时间戳最终产物和宿主机核实为准。文档中的旧计划不能自动替代用户的新请求。

本次会话收尾仅复核进度、保留旧固件交接并写本文件；**没有启动新一轮训练、没有删除素材、没有改验收口径、没有烧录，也没有宣称目标已完成。** 新会话读本文件后应能直接解释当前状态并从第10节继续。

## 12. 后续在线测试补充（2026-10-19 14:40，Asia/Shanghai）

用户最新要求：将 ESP32 摄像头与 YOLO 接起来直接在线试用；批量拍摄、标注 ESP32 训练素材耗费人力，目前不走这条路线。用户已重新联网并暂停原网页，`http://172.20.10.13/` 本轮已重新连通。

- 新入口：`host_action/实时动作识别.sh`（运行后输入当前网页地址），说明 `host_action/实时动作测试.md`。只保存预测文字，不保存原始图像/视频，不训练、不烧录。
- 明确加载本文件第5节旧最佳视频模型，额外展示完整 POLAR 最佳 YOLO 九类静态检测；两者分开显示与记录，静态 lying 不细分成 prone/curled_up，也不作为 fall_event。
- HTTP 输入改用 `http_mjpeg.py`，复用现有 `dataset_tool` 有界 multipart 解析器；原因是 OpenCV HTTP/FFmpeg 实测有超时与解码告警。相关17项已有回归测试通过。
- 已做清晰/流畅模式接收短测，约5.70/6.36 FPS，但长间隔明显；本轮临时切换为现有 fast 320×240 模式，无固件修改。不要将平均接收 FPS 当成稳定时序输入。
- 新读取方式约20秒无预览测试正常结束，最后预测时累计接收99帧；19次输出全为历史不足且未检测到人，不能评价动作准确率。日志 `host_action/data/runs/esp32_live_20261019_143851_905807/predictions.jsonl`。后续还要查看现场入镜与预览测试结果，不能把此项写成七类动作已通过。
- 在线预览是当前任务，不应据第10节自动恢复公开数据续训，也不应要求用户拍摄大批训练素材。所有旧公开基准成绩保持不变。

## 13. 在线预览帧率修复（2026-10-19 14:58，Asia/Shanghai）

用户指出清晰模式原网页曾稳定约20 FPS，并现场确认原网页当前仍流畅。检查确认新增识别窗口原先只在动作结果输出（每0.3秒）时刷新，最多约3.3 FPS；因此不能将原窗口卡顿笼统归因于网络。

- `http_mjpeg.py` 新增持续接收、仅保留最新画面的 `LatestHTTPMJPEGCapture`。时序输入使用真实接收时间，不用推理结束时间代替。
- `live_preview.py` 让主线程显示最新画面，独立线程运行推理；窗口显示接收 `RECEIVE` 和显示 `PREVIEW` 两个 FPS。慢推理不阻塞收流或显示，也不积压旧画面；过期动作显示未知。
- 21项相关测试通过，包含20 FPS模拟输入、每次0.3秒慢推理时预览仍持续刷新，以及断流/退出/最新帧边界。
- 用户暂停原网页后，保持clear 640×480进行实机测试。日志 `host_action/data/runs/esp32_live_20261019_145708_664107/predictions.jsonl`；后半段20～约40秒接收/显示均约22～25 FPS。开头仍有真实接收停顿，不能报告为全程稳定20 FPS。摘要在同目录 `frame_rate_summary.json`。
- 这次验证画面刷新和流水线解耦，没有评估动作准确率，没有训练、录像或修改固件。该次有限时长识别进程已结束。启动仍用 `host_action/实时动作识别.sh`。

## 14. 网页动作识别选项（2026-10-19 15:25，Asia/Shanghai）

用户要求直接在网页里增加动作识别选项，避免单独的 OpenCV 窗口。已在现有 `components/BSP/RGB_camera/camera_web.html` 的摄像头菜单加入“动作识别 · YOLO”，配套电脑端服务 `host_action/action_web_server.py`。入口为 **http://127.0.0.1:8765/**，启动用 `host_action/网页动作识别.sh --board http://172.20.10.13`，说明在 `host_action/网页动作识别.md`。

- 电脑网关直接提供更新后的工作台 HTML，并代理 RGB/热成像 API。浏览器视频与 GPU 模型共用一个上游 ESP32 视频连接，原 JPEG 在内存中转发；推理频率不限制视频转发频率，不采集训练素材。
- 选择动作识别启动已有视频模型、人物跟踪与 POLAR 静态姿态模型。网页显示中文动作、独立静态姿态、人框、接收 FPS 和帧龄。暂停/切换停止本服务拥有的识别进程；无状态心跳15秒也会停止 GPU。模型和摄像头断流支持重连，过期结果清空。
- 已在实际网页观察到人框和“坐姿”输出；视频动作因历史不足显示“暂不确定”。20秒文字状态检查中18/20次得到新鲜预测，接收 FPS 中位数2.35，存在停顿；切回 RGB 后一次快照14.73 FPS。**当前没有证明网页识别下稳定20 FPS，低帧率原因尚未确认，也没有进行七类动作准确度验收**。不要把 UI 接入成功当成精准识别通过。
- 相关26项 Python 测试与10组网页行为检查通过，覆盖共享连接、慢推理、断流恢复、暂停/切换、过期结果以及旧 RGB/热成像行为。实际切回 RGB 已核实 worker 状态 idle、预测清空。
- 只新增文字日志：`host_action/data/runs/web_actions_*/` 和 `web_gateway_check_20261019.json`。本地服务 runtime 是 `host_action/data/runs/action_web_server.json`，服务日志是同目录 `action_web_server.log`。本轮以独立会话启动服务，不依赖临时测试终端。检查当前 runtime 和 `/proc` 后再管理进程，不用历史 PID。
- 本轮**未烧录固件**，板子原地址仍是旧网页；当前可用入口是上述电脑本地工作台。固件 HTML 源码已修改，但编译/烧录尚未执行。电脑负责 YOLO，ESP32 仍只负责采图。没有修改模型权重或旧公开成绩。

## 15. 雷达 USB 验证与 ESP32 单向接收准备（2026-10-20）

最新目标：保留 ESP32-S3-CAM N16R8 的 OV2640 和 MLX90642，再评估 TI IWR1843BOOST 的接入。
用户选择**只用杜邦线、不焊接**。当前执行顺序是雷达独立 USB 验证 → 核实实板通路 → ESP32 单向接收 → 验收后再做 Wi-Fi 转发。
雷达现有 Python 模型和 RGB YOLO 在电脑运行；`/home/violet/esp/毫米波雷达检测/project/main.py`
含桌面环境、串口和模型依赖，不能原样运行在 ESP32 上。ESP32 当前新增的是数据接收诊断。

### 先做 USB 验证

- 雷达独立 5V 电源（建议 3A），XDS110 Micro-USB 接电脑，暂不接 ESP32 杜邦线。
- 新入口：`/home/violet/esp/毫米波雷达检测/project/雷达USB诊断.sh`，使用现有 ESP-IDF Python 中的 pyserial，不加载神经网络。
- `--list-ports` 只枚举；控制口 Application/User UART 为 115200，数据口 Auxiliary Data Port 为 921600，均为 8N1。
  只有标签和同板序列号能唯一确定时才自动选择，其他情况需要显式指定两口，不能按 ACM 编号猜。
- 默认下发已有 `resources/configs/profile_breathing.cfg`，逐条核对 `Done`，检查 SDK 3.x 完整包、点云、128-bin 距离像和帧号。
  对畸形、截断、丢帧、重复、倒退或结束前 1 秒断流判失败。结束默认发 `sensorStop`；失败/中断也尝试停止。
- `--listen-only` 不写串口，`--leave-running` 只在诊断成功后保持运行，用于后续 ESP32 接收观察。
- 报告默认保存在该项目 `results/radar_usb_时间.json`。空场零点云可存在；链路通过不等于人员识别通过。
  UART 帧无 CRC，PC 无法读取 XDS110 的 UART 硬件错误计数，不能把结构通过写成零误码或准确度通过。

完整命令、接线图和故障分支：`/home/violet/esp/毫米波雷达检测/project/RADAR_BRINGUP.md`。

### 杜邦线必须满足实板条件

官方 TI SPRR370 中 `RevD/PROC051D(002)_Sch.PDF` 第 11 页显示：
**J5.9 MSS_LOGGER TX 的 R26 为 DNP**。J6.5/J6.7 控制通路也有 DNP，XDS110 TX 与外部 TX 还涉及争用。
ESP32 当前代码 GPIO21 未被相机/热像/LED 占用，但未拿到这块实板完整原理图，排针仍需现场核对。

只有断电核实 R26 连通且 GPIO21 排针正确后才接两根线：

| 雷达 | ESP32 |
| --- | --- |
| J5.9 MSS_LOGGER TX | GPIO21，UART2 RX |
| J5.2 或 J6.4 GND | GND |

不接 ESP32 TX，不互连两板电源引脚；雷达配置仍由电脑 USB 下发。R26 未装/不通则按不焊接要求停止杜邦线方案，保留雷达 USB 接电脑。
J5.9 是连接器脚号，不是 GPIO9；N16R8 的 GPIO35～37 不用于本方案。

### 已实现与验证边界

- 新增 `components/BSP/Radar_diagnostics/` 的有界 SDK 3.x C 包解析器和 UART2 RX-only 任务，
  通过 BSP `Kconfig.projbuild` 的 `CONFIG_RADAR_UART_DIAGNOSTICS` 控制，**默认关闭**。
  启用时接收 GPIO21、921600 8N1，无 TX 路由或雷达控制命令。
- 任务先于 Wi-Fi 启动，每秒记录字节/完整帧/点云/距离像、帧号缺口、畸形/截断、溢出和 UART 错误。
  需要 128KiB PSRAM 包缓冲、16KiB UART RX 缓冲及任务栈；先测接收，再测 RGB/热像/雷达并发。
- 软件测试：`project/tests/test_radar_diagnostics.py`，22 项通过，包括坏包/拆包/帧号、CLI 错误/超时/停止清理、断流、完整提示符等待，
  真实 pyserial 配合 Linux PTY 双串口，以及 `-O3 -ffast-math` 下 C/Python 解析结果比较。均不算硬件验收。
- ESP-IDF **v5.4** 下两种构建通过：项目默认关闭雷达的 `build/visual_recognition.bin`（0xe7e20 字节），
  临时启用配置 `/tmp/radar-uart-enabled-build/visual_recognition.bin`（0xec2d0 字节）。
  默认 `sdkconfig` 仍关闭雷达；启用构建使用单独的 `/tmp/radar-uart-enabled.sdkconfig`，**没有烧录**。
  编译日志分别为 `/tmp/radar-default-build.log`、`/tmp/radar-enabled-build.log`，临时目录不是长期产物。
- 最初受限执行环境未显示 `/dev/ttyACM*` 或 `/dev/ttyUSB*`，该环境的枚举结果保存为
  `/home/violet/esp/毫米波雷达检测/project/results/radar_usb_initial_check_20261020.json`，
  `status=needs_connection`、`hardware_verified=false`。**它不能代表宿主机未接线；后续宿主机实测已更正，见下文。**
- **未新增雷达 Wi-Fi 转发或网页显示**。先完成 USB 验收，再完成 10 分钟 UART 接收及 30 分钟三传感器并发测试，之后才实施转发。
  未训练/修改雷达或 RGB 模型。后续不要直接刷写或跳过上述实板门槛。

### 宿主机 USB 实测通过及旧结论更正

用户提供接线前后 `lsusb`，新增 `0451:bef3`。宿主机已确认 `/dev/ttyACM0`、`/dev/ttyACM1`
均由 `cdc_acm` 驱动，属于同一 XDS110，序列号 `R2101050`；接口分别为 00（CLI）和 03（数据）。
CH340 的 `/dev/ttyUSB0` 是另一个设备，本次未打开或操作。USB ID 数据库显示的 `CC1352R1 Launchpad`
不应代替实际设备描述符和应用协议判定，当前描述符为 XDS110，雷达协议已经验证。

首次宿主机测试发现 CLI 残留字符，重试后发现下一条 `flushCfg` 的开头丢失。
诊断工具原先仅等 `Done` 就发下一条，回复可能还未打印完 `mmwDemo:/>`；
已改为同时等待成功标记与完整提示符，加入完整/分片提示符回归测试，22 项通过。
失败记录保留在 `project/results/radar_usb_host_check_20261020.json`、`radar_usb_host_retry_20261020.json`。

修复后使用 `/dev/ttyACM0`（115200）和 `/dev/ttyACM1`（921600），下发原呼吸配置并采集 15 秒：
30 条命令全部成功；645408 字节、75 完整帧、75 非空点云帧、累计 286 点，75 个 128-bin 距离像。
帧号缺口/重复/倒退、畸形/截断/丢弃字节均为 0，采集结束帧龄 0.167 秒。
报告 `/home/violet/esp/毫米波雷达检测/project/results/radar_usb_prompt_check_20261020.json`
为 `status=pass`、`hardware_verified=true`、`person_detection_verified=false`。
结束已发送 `sensorStop`、释放双串口；未刷固件、未加载模型、未接管 ESP32。
USB 采集链路已通过，R26/GPIO21 通断、ESP32 单向收数、三传感器并发和识别准确率仍未验收。
后续代理不能依据受限环境 `/dev` 的空列表断言用户没接线；需要核实宿主机视图。

### 实板照片补充

用户照片已确认板上丝印为 **PROC051 Rev C**，型号标签 IWR1843BOOST。
后续定位优先使用 SPRR370 的 Rev C 原理图/装配图；Rev C 第 11 页 R26 同样标 DNP。
R26 在天线面 J1 附近，装配图原方向为 J1 上方小电阻排中 R179 与 R27 之间；
按用户第二张照片的竖向方向，在 J1 长接口右侧。不要误认背面 U6 上方的 R126。
照片不足以确定 R26 安装状态及通断；未因此批准杜邦线接入。

随后直接核实官方 **RevC/PROC051C(002)_BOM.xls**：Variant 002、IWR1843BOOST，
包含 R26 的 0Ω、0201 电阻条目 **Quantity=0**，原理图第 11 页也标 DNP。
这已明确原厂不安装 R26，无需反复要求用户拍照或测量来判断原厂设计。
若用户板未改装，按不焊接约束停止 J5.9 杜邦线方案，保留已验证的雷达 USB 直连电脑；
ESP32 继续采集 RGB/热像并经 Wi-Fi 传电脑。ESP32 雷达 RX 诊断保持默认关闭。
只有确认板被补焊/改装后，才有必要实测当前 R26 通路。
原始 PDF、XLS 和 BOM 条目摘录已保存到 `/home/violet/esp/毫米波雷达检测/project/docs/hardware/`。

### GPIO 复用替代方案：更正“R26 未装就只能 USB”的结论

用户提出把其他 GPIO 复用为 TX/RX。核对 IWR1843 数据手册表 6-1、Rev C 原理图
第 2/11/13 页与 Variant 002 BOM 后，找到无需补装 R26 的硬件候选：

- **数据 TX：H14（雷达 GPIO4），Mode 6 MSS_UARTB_TX → AR_BSS_LOGGER → 已装 R31 → J5.13。**
- **RX 候选：P4（雷达 GPIO28），Mode 6 MSS_UARTB_RX → AR_SYNC_IN → 已装 R165 → J6.9。**
- R31、R165 属于 BOM 已装 58 只 0Ω 电阻条目；H14 到 XDS110 的 R135 为 DNP。
- 因此“原厂 J5.9 断开”成立，但不能据此推断全部不焊接串口方案均不可行。

先考虑 H14/J5.13 → ESP32 GPIO21 与 GND 两根线，电脑继续通过 UARTA USB 配置。
需要先修改雷达 MSS 固件的 PinMux 初始化、检查后续覆盖、构建刷写验证。
UARTB RX 即使映射到 P4，也不会自动变成现有 UARTA CLI，双向控制需要驱动和命令接收逻辑。
不要把雷达 GPIO4 与 ESP32 GPIO4 混淆，后者被摄像头占用。

当前在雷达项目中仅找到 Python/.cfg，未找到 TI MSS/DSS 固件源码/bin；常见 TI SDK 目录也未发现工具链。
本轮只完成可行性和连线依据核对，没有改雷达固件、没有刷写、没有实测 H14/J5.13。
ESP32 RX 诊断保持关闭，USB 直连继续作为已验证基线。
后续围绕该替代方案推进，不要再默认要求补焊 R26，也不要将芯片复用支持写成成品固件已支持。
具体依据与下一步见 `project/RADAR_BRINGUP.md` 的“无需焊接的替代通路”相关小节。


## 16. 保留原串口的雷达固件与网络传输实现（2026-10-20）

用户明确授权“开始修改和烧录雷达，但保留最开始的串口引脚，不要把他的功能给占用了”，同时要求更改项目传输。
这授权雷达刷写，前文“后续不要直接刷写”的旧阶段约束不能当作再次索要授权的理由。
不焊接要求继续有效。当前必须等用户切换实板 SOP2，属于物理操作依赖，不是审批或工具权限拒绝。
已发异步操作请求：雷达独立电源/XDS110 USB 保持、暂不接 ESP；SOP2→ON、其他 SOP 保持原位，再按 SW2/NRST。
**截至本节记录：用户尚未回复完成；没有执行 Flash 写入，也没有烧录 ESP32。不要标记为已烧录。**

### 雷达源码与最终产物

- 宿主机串口 `version` 实测 SDK **03.05.00.04**、IWR18xx non-secure、ES02.00。
  原始回复在 `project/results/radar_version_before_pinmux_20261020.json`。
- 从 TI 官方下载同版本 SDK 和 UniFlash 9.7.0 到 `/home/violet/esp/tools/ti`，SDK MD5 与官方文件一致。
  工具链、SYS/BIOS、XDC 安装在项目；Mono 运行依赖通过 apt download 下载后解压在项目，没有安装系统包。
  TI 32位工具运行需要宿主机执行；受限环境会报 bad system call。
- 可评审源码与构建脚本：`/home/violet/esp/毫米波雷达检测/project/firmware/iwr1843_uart_mirror/`。
  `src/mss/mss_main.c` 保留 UARTA N4/RX、N5/TX 和 UARTB F14/TX，只新增 H14/Mode6 同路 TX。
  没有映射 P4/RX，不接管 UARTA CLI，未改算法、波特率、TLV 或模型。
  Pinmux 驱动为逐引脚独立寄存器写入；源码加入复用读回断言。
  `src/mss/mmw_cli.c` 原 queryDemoStatus 增加构建标识 `uartb-mirror-20261020` 和 F14=6/H14=6/N4=2/N5=5。
  `MmwDemo_debugAssert` 宏会重复求值，设置函数结果先赋变量再断言，避免函数副作用重复执行。
- MSS/DSS 与最终 metaimage 构建通过，日志 `build.log`，完整差异 `uart_mirror.patch`。
  旧 TI 工具会把中文绝对路径写坏到依赖文件，`build.sh` 已在工具目录的 ASCII 路径暂存构建。
  修改后雷达镜像 `artifacts/iwr1843_sdk3504_uartb_F14_H14.bin`，哈希见同目录 `SHA256SUMS`。
- `recovery/xwr18xx_mmw_demo_sdk_03_05_00_04_stock.bin` 是 TI SDK 自带同版本恢复镜像，
  **不是从当前板读出的完整 Flash 备份**；原始 N4/N5/F14 路由源文件也保存。烧录不使用整片格式化。
- `iwr1843_serial.ccxml` 使用官方 Serial Connection 与全部对应串口驱动描述，UniFlash 后端预检查通过。
  GUI 安装器提示 libusb0.1/libgconf 缺失，但实际 CLI/Python 后端已验证能列出 Format 操作；不要因此安装无关 GUI 包。
  直接调用 DSLite 二进制；TI 的 dslite.sh 使用 eval，会重展开参数，故脚本绕开它。
- `flash.sh --port /dev/ttyACM0` 在宿主机核对 VID/PID=0451:bef3、serial=R2101050、interface=00、SHA256，
  以 Meta Image1、DownloadFormat=false 写入。`--stock` 可恢复 TI 原版。
  需要显式宿主机权限才能看到设备；不要根据受限 `/dev` 空列表判断未连接。

### 下一次继续操作

1. 用户回复已进入 SOP2=ON 的烧录模式后，执行：
   `bash /home/violet/esp/毫米波雷达检测/project/firmware/iwr1843_uart_mirror/flash.sh --port /dev/ttyACM0`
   宿主机执行，保留生成的 flash_mirror_*.log。烧录授权已经给出，不再问“是否同意烧录”。
2. UniFlash 成功后需要用户 **SOP2→OFF，再按 SW2/NRST**，普通串口不能替代拨动实体开关。
3. 使用 `/home/violet/.espressif/python_env/idf5.4_py3.10_env/bin/python` 执行固件目录 `verify.py --cli-port /dev/ttyACM0 --data-port /dev/ttyACM1`。
   它检查版本、构建标识和 4 个 Pad 的复用读回，再采集 15 秒原 USB 数据，报告 `project/results/radar_mirror_usb_*.json`。
   UART flash 接口不支持完整读回校验；烧录器成功不替代重启/USB 帧验收。
4. 原 USB 验收后，断电接雷达 J5.13→ESP GPIO21、J5.2 或 J6.4 GND→ESP GND。
   不接两板电源或 ESP TX；GPIO21 实板排针仍需核对。第一轮 ESP 固件选 uart_rx。
5. 10 分钟 UART、30 分钟 RGB/热像/雷达并发通过后，才启用 uart_tcp 并验收网络。

### 传输代码与验证

- ESP `radar_stream` 增加有效完整帧回调，`radar_uart_diagnostics` 不阻塞地提交到 `radar_tcp_bridge`。
  TCP 3333 在获得 Wi-Fi IP 后启动，3×128KiB PSRAM 槽、有界队列；满则丢整帧，单帧发送超过500ms断开。
  旧会话/超过1秒排队帧丢弃，UART任务不等待socket。打印 offered/sent/dropped/queued。
  `CONFIG_RADAR_TCP_BRIDGE` 依赖 UART 诊断，均默认关闭。主机原 HTTP RGB/热像和 YOLO 采流不改。
- 电脑 `app/radar_transport.py` 增加只读 TCP 适配器，`main.py`/`app.runtime` 支持互斥 `--data-tcp HOST:PORT` 或旧 `--data-port`。
  仍需原 USB CLI 配置。模式切换停止旧 reader，重连 TCP 和清旧包后配置，避免旧帧混入新模式。
  EOF/网络错误/5秒无字节失败退出，不自动续用旧模型历史；模型权重与输入转换不变。
  主程序 CLI 发送已统一为实测过的 Done+完整提示符等待，避免旧20ms固定等待的掉字问题。
  主解析器增加 TLV 结构验证和半秒部分包过期，不把畸形点输入模型。
- `radar_diagnostics.py` 同样支持 USB CLI + TCP 数据，不加载模型。
  `data_transport` 区分本次采集链路，不能把合成回环数据或USB通过当成ESP/Wi-Fi验收。
- 30 项软件测试通过，证据 `project/results/radar_transport_software_tests_20261020.log`：
  包括原串口模拟、TCP真实回环拆包/EOF/重连/超时、USB CLI PTY+TCP诊断集成、原控制口模式切换、C回调只转发完整有效原帧。
- ESP 三种构建通过：disabled=0xe7e90、uart_rx=0xec340、uart_tcp=0xece20 字节。
  长期产物/日志/哈希在 `/home/violet/esp/Visual_recognition/artifacts/radar_bringup_20261020/`。
  项目 `sdkconfig` 仍关闭雷达；源码新增文件后旧构建需 `idf.py reconfigure build` 才能更新 SRC_DIRS glob。
- **未实测：新雷达固件启动、USB原功能保留、H14排针输出、ESP杜邦线接收、Wi-Fi传输与三传感器并发、人员识别准确率。**

## 17. 首次烧录握手失败，未进入 Flash 写入（2026-10-20 21:05）

- 用户回复“已进入烧录模式”，随后在宿主机执行已授权的 `flash.sh --port /dev/ttyACM0`。
- 目标 XDS110 VID/PID、序列号、接口 00、两份镜像 SHA256 均通过。串口成功打开并设置 break，
  随后 UniFlash 报 `Received unexpected data` / `Not able to connect to serial port`，退出码 1。
  日志 `project/firmware/iwr1843_uart_mirror/flash_mirror_20261020_205949.log`。
- **没有到下载/擦除阶段，不得标记雷达已烧录。** 不能把工具末尾通用错误当作权限/串口不存在证据。
- 失败后 115200 被动读取为空，见 `project/results/radar_flash_handshake_passive_20261020.json`。
- 检查本地 TI `mmWaveProgFlash.py` 发现空读比较用字符串，而 pyserial 返回 bytes；因此超时可能被
  报成“意外数据”。这是错误诊断的候选因素，尚未证明是硬件握手失败的根因，未修改厂商后端。
- 不发送 Flash 命令的 break 测量收到单个 `00`，见 `radar_flash_break_probe_20261020.json`；
  单个字节不是完整引导 ACK。第二次测量 `radar_flash_reset_probe_20261020.json` 等待物理复位。
- 已异步请求用户确认 SOP2=ON、SOP1=OFF、SOP0=ON，并按 SW2/NRST（不是 SW1）。
  这是硬件操作依赖，烧录授权仍有效。需要记录真实握手结果后再继续官方烧录流程，禁止盲目重刷。
- ESP32 仍未烧录，H14 排针和 Wi-Fi 仍未验收；第 16 节编译与软件测试结果继续有效。

## 18. 雷达 Flash 写入成功，待运行模式复位与原 USB 验收（2026-10-20 21:07）

- 用户回复“已复位”后，使用同一官方 UniFlash 后端、同一镜像与端口重新烧录；本次引导握手、
  器件识别、镜像头检查均通过，323844 字节 META_IMAGE1 成功写入 SFLASH，退出码 0。
- 成功日志：`/home/violet/esp/毫米波雷达检测/project/firmware/iwr1843_uart_mirror/flash_mirror_20261020_210636.log`。
  关键输出 `SUCCESS!! File type META_IMAGE1 downloaded successfully to SFLASH.`，最终 `Success`。
- 结构化记录：`project/results/radar_mirror_flash_success_20261020.json`。
- 未修改 TI 后端。第一次失败与复位前的状态有关，但没有足够测量断言精确根因；
  break 探针的等待窗口可能早于用户复位结束，不能将只收到单个00当作复位后无响应的证据。
- **雷达已烧录；新固件实际启动、原 USB 功能与 H14 排针还没有验收。ESP32 未烧录。**
- 已异步请求用户 SOP2→OFF、SOP1=OFF、SOP0=ON，然后按 SW2/NRST，保持独立供电/USB，不接ESP。
- 用户回复运行模式已复位后，直接在宿主机运行（不再重复烧录）：
  `/home/violet/.espressif/python_env/idf5.4_py3.10_env/bin/python /home/violet/esp/毫米波雷达检测/project/firmware/iwr1843_uart_mirror/verify.py --cli-port /dev/ttyACM0 --data-port /dev/ttyACM1`。
  验证 SDK/构建标识、F14=6/H14=6/N4=2/N5=5，再采集15秒USB雷达帧。
- 原 USB 通过后再进行第16节的 J5.13→ESP GPIO21、GND共地及ESP仅接收验收；
  用户不焊接和不占用原 UART 的要求继续有效。

## 19. 雷达原 USB 验收通过，GPIO21 已确认，ESP 下载链路待接通（2026-10-20）

- 用户切回运行模式后，执行固件目录 verify.py；退出码0，status=pass，问题列表为空。
  实测报告：`project/results/radar_mirror_usb_20261020_210842.json`。
- SDK03.05.00.04、IWR18xx non-secure；queryDemoStatus 返回构建标识 uartb-mirror-20261020，
  F14=6/H14=6/N4=2/N5=5，原 UART 与新增 H14 复用读回符合预期。
- 15.603秒收651616字节、75完整帧、75非空点云帧合计582点、75帧128bins距离像；
  gaps/duplicate/backward/invalid/truncated/discarded均0，传感器验收后已停止。
  这是原 USB 链路与引脚复用读回验收，不是 H14排针/ESP接线/Wi-Fi验收，也不是识别准确率。
- 用户确认 ESP32 GPIO21 没有连接其他引脚；用户给出的全部RGB宏与 camera_pins.h一致。
  项目热像GPIO2/14、LED1也不占GPIO21，下一阶段用UART2 RX GPIO21，921600 8N1，不配置TX。
- uart_rx长期产物与 manifest.json 的SHA256、大小全部核对通过。
- 宿主串口列表仍有XDS110 ttyACM0/1与CH340 ttyUSB0。对ttyUSB0执行esptool chip_id，
  自动复位后报 No serial data received，退出码2。**没有写入ESP Flash，不能把CH340就认定ESP已连接。**
- 已异步请求确认ESP下载USB接电脑，并按ESP BOOT+RST/EN进入下载模式；雷达保持正常模式。
  收到回复后重新读芯片/Flash信息，确认是ESP32-S3和16MB，再保留现有Flash基线、烧录uart_rx。
- 实际接线仍待用户完成：两板断电后雷达 J5.13→ESP GPIO21，J5.2或J6.4→ESP GND；
  不连接两板电源、不接ESP TX，电脑继续用雷达USB配置。

## 20. ESP32 uart_rx 已烧录并启动，待实物接线/联网验收（2026-10-20 21:26）

- 用户回复已完成ESP BOOT/RST操作。重新枚举发现新CH340 ttyUSB1（USB location3-2）；
  ttyUSB0仍没有芯片回复。**真正ESP下载口是ttyUSB1，不是旧ttyUSB0。**
  芯片实测ESP32-S3 QFN56 rev0.2、MAC1c:29:04:26:cb:3c、16MB Flash、内置8MB PSRAM。
  雷达XDS110双ACM口在本阶段已不在设备列表，后续数据验收须重新接回雷达USB。
- 在真实ttyUSB1上 default_reset 已多次成功，今后优先自动复位烧录；不要由于旧ttyUSB0失败
  就推断每次都需要用户手动BOOT。
- 备份读取921600和460800均报Corrupt data（expected0x1000 received0xfeb），无写入；
  改115200成功读取前2MB，耗186.7秒，随后verify_flash硬件MD5匹配。
  备份覆盖本次全部写入地址、原NVS；**不是完整16MB备份**。其余文件系统未写入。
  现有分区表与目标字节完全相同。备份、清单和回退步骤在
  `/home/violet/esp/Visual_recognition/artifacts/radar_bringup_20261020/recovery_device_1c290426cb3c/`。
- 使用长期产物 uart_rx，115200写bootloader@0、partition@0x8000、app@0x10000，
  DIO/16MB/80MHz，三个文件均Hash of data verified，退出码0。没有整片擦除，保留NVS与文件系统。
  日志 `project/results/esp_radar_uart_rx_flash_20261020.log`。
- 自动重启后45秒日志：ESP-IDFv5.4、8MB PSRAM memory test OK、
  UART2 RX-only enabled GPIO21 921600 8N1；无panic/brownout，UART计数和overruns/errors均0。
  原下载/调试UART0继续保留，不配置ESP TX。TCP阶段尚未启用。
- Wi-Fi持续reason201，SDK枚举WIFI_REASON_NO_AP_FOUND；没有获得IP。main按原流程
  等待Wi-Fi后才启动RGB/热像，所以本次不能标记摄像头、热像或Wi-Fi雷达已验收。
  启动日志/JSON：`project/results/esp_radar_uart_rx_boot_20261020.{log,json}`。
- 用户已确认GPIO21空闲、RGB宏与项目一致。已异步请求：两板断电接雷达J5.13→GPIO21，
  雷达J5.2或J6.4→ESP GND，不互接电源、不接ESP TX；两板分别上电、接回雷达USB，
  雷达SOP2保持OFF；打开项目原来2.4GHz热点，回复“接好了”。这是物理依赖，不是索取烧录授权。
- 下一步：重新枚举宿主串口确认XDS110/ESP，不假设原编号；不再烧录现有uart_rx。
  打开ESP115200日志（DTR/RTS=false，避免复位），电脑USB CLI下发已验证雷达配置并保持sensor运行，
  采ESP日志对比完整帧/字节/缺口/错误；先10分钟UART，再30分钟RGB/热像/雷达并发。
  诊断默认结束会sensorStop，连续验收要明确保持运行并最终停止；不要把0字节直接判为接线坏。
- 目前项目sdkconfig仍默认关闭雷达；实际板子运行uart_rx快照，manifest已注明flashed_variant。
  待接收验收后再决定启用默认配置/TCP，不能把后续默认build误当uart_rx。

## 21. 杜邦线真实收帧已通，UART/RGB长测进行中（2026-10-20）

- 用户确认两根线、独立供电、两板USB已接好，串口正常。宿主重新枚举ESP为ttyUSB1
  （CH340 location3-1.1），雷达仍XDS110 R2101050 ttyACM0控制/ttyACM1数据；ttyUSB0是另一路。
- 最初首条sensorStop被识别为带乱码前缀的命令，未启动采集；发送空行、收到完整mmwDemo提示符
  后version/queryDemoStatus正常。证据radar_cli_wired_resync_20261020.json；没有修改雷达固件。
- 第一轮20秒：USB100帧，ESP99帧；摄像头初始化期间ESP出现一次overrun、truncated与gap。
  证据esp_uart_acceptance_20261020_214602.{json,log}。不得把这轮标记完整验收通过。
- 保持雷达停止，ESP启动稳定12秒后再下发配置，30秒对照通过：USB/ESP均150帧、436点、
  150距离像、1289696字节；gaps/duplicate/backward/invalid/truncated/overruns/uart_errors均0。
  证据esp_uart_acceptance_20261020_214758.json。这确认J5.13/R31/H14与ESP GPIO21实物通路。
  启动阶段溢出根因未精确定位，当前验收条件是先让ESP Wi-Fi/摄像头启动完成再启动雷达。
- 新实机工具esp_uart_acceptance.py：同时采USB帧与ESP日志，先停雷达等待启动稳定，
  测试结束停雷达、等待计数稳定，比较完整字节/帧/点/距离像与错误增量。
- 正在运行600秒验收，证据写入results/esp_uart_acceptance_20261020_214944.{live.json,log,json}；
  目前已超过7分钟，超过2200帧，各错误为0。最终json只有完成后才生成，不能提前标记通过。
- 同时读取RGB 81端口stream（570秒），结束写esp_rgb_uart_concurrent_20261020.json；
  目前约30FPS、超过11000 JPEG帧、invalid=0。不能在采流完成前复位/烧录ESP。
- ESP Wi-Fi已联网，实际IP172.20.10.13，/status与/capture均200，JPEG首尾标记正常。
  /thermal/status报告未连接；用户明确回复“目前没有接热像模块”，本轮只验收RGB+雷达，
  不修复未连接硬件，不声称三传感器并发通过。HTTP证据esp_rgb_thermal_wired_status_20261020.json。
- 采集打开串口时观察到ESP启动日志，Linux ttyUSB1 HUPCL原为true，已设false以防关闭
  监视器复位打断视频，未发串口业务数据；见esp_console_hupcl_20261020.json。
- Wi-Fi阶段只准备了radar_wifi_acceptance.py：原USB与生产TCPDataPort适配器同时采集，
  比较协议帧和整段字节SHA256、缺口、无效包，结束停雷达。尚未烧录TCP或运行该阶段。
- 下一步：等待上面两个运行中验收最终报告；UART通过后，在雷达停止、RGB采流完成时
  启用已准备的uart_tcp版本并做USB/Wi-Fi对照。用户已授权整体传输实现，无需再次索取烧录许可。
  项目sdkconfig目前仍关闭雷达，设备目前实际运行uart_rx快照；最终要更新配置与实际功能一致。

## 22. UART 与 RGB 并发结果，按用户要求结束后续测试（2026-10-20）

- 两个既有采集任务均已正常结束，不再启动测试或烧录 TCP 固件；雷达在验收结束时已 sensorStop。
- `results/esp_uart_acceptance_20261020_214944.json`：pass，600.514秒，USB与ESP均25764704字节、3000完整帧、8054点、3000距离像（每帧128 bins）；缺口、重复、倒序、无效/截断帧、UART溢出和错误均0。
- `results/esp_rgb_uart_concurrent_20261020.json`：pass，570.008秒收到17505张JPEG，平均30.710 FPS，JPEG标记错误0；其中约550秒与UART采集重叠。网页 `http://172.20.10.13/`，视频 `http://172.20.10.13:81/stream`。此处帧率为采图传输，不是YOLO推理帧率。
- 用户确认热像未连接，不声称热像或三传感器并发通过；未验收人体识别准确率。
- 启动顺序仍需：ESP完成联网及摄像头初始化后再启动雷达。较早的启动并发曾出现一次UART溢出；未修改ISR/核绑定，不声称任意启动顺序均无丢帧。
- 当前设备实际运行已烧录的 `uart_rx`，雷达原USB控制/数据通路保留。ESP只接收GPIO21，不配置TX，雷达配置仍走USB。
- Wi-Fi雷达转发及电脑TCP输入代码已实现，30项软件测试通过；最终TCP固件已编译，保存在 `artifacts/radar_bringup_20261020/uart_tcp_final/`，**未烧录、未做网络硬件验收**。因此还没有完成雷达经ESP Wi-Fi到电脑的端到端链路。
- 项目当前sdkconfig已开启UART诊断与TCP3333，用于上述待烧录候选构建；这与板上uart_rx版本不同。不要沿用早期章节“项目sdkconfig仍关闭雷达”的当前状态描述。

## 23. 雷达 Wi-Fi → 电脑模型链路已运行（2026-10-20）

用户明确要求“开始执行雷达 Wi-Fi 与电脑模型的完整链路”，取代上一节停止后续测试的范围。现已完成：

- 已核对并烧录 `artifacts/radar_bringup_20261020/uart_tcp_final/`，ttyUSB1/115200，三个文件哈希通过。原UART、摄像头、GPIO21单向接线保留。日志 `project/results/esp_radar_tcp_flash_20261020.log`。
- 初次Wi-Fi对照中USB/TCP SHA256相同但TCP解析丢两帧，定位为解析器半秒分片超时。TCP解析改为5秒等待，与TCPDataPort断流边界一致；UART仍0.5秒。修改诊断、验收与生产RadarSession，新增分片延迟回归。
- 修复后 `results/radar_wifi_acceptance_20261020_221109.json` pass：100帧、336点、860480字节，USB/TCP逐字节哈希相同，缺口/无效/截断均0。31项相关回归通过，日志 `radar_tcp_fragment_regression_host_20261020.log`。受限环境首次回归4项socket权限错误不能当成代码失败。
- 原项目 `.venv` 是Windows复制环境；新增 `.venv-radar`，基于已有yolo Python3.11并继承其torch，新依赖仅安装于此隔离环境。TensorFlow CPU2.21.0、Keras3.14.1、scikit-learn1.9.0与模型元数据对齐，requirements-linux.txt留存。未改模型权重。较早 `.venv-linux` 是未完成的Python3.14候选，不使用。
- 启动用 `project/雷达WiFi运行.sh`；运行main.py --data-tcp 172.20.10.13:3333 --no-gui --web-port 8767，USB CLI固定XDS110 R2101050 if00。设备数据USB口未用于模型。原控制配置仍走雷达USB，当前不能拔掉雷达USB后声称完全无线启动。
- 雷达模型PID记录 `results/radar_wifi_models_runtime_20261020.json`，日志同名.log。两个模型均成功加载，运动模型已持续推理并发布真实事件 `radar_wifi_model_events_20261020.json`；呼吸模式实机推理本轮未触发，不声称通过该模式验收。
- 调试期间打开ESP串口再次触发POWERON复位并使首次模型TCP超时退出，保留失败日志；关闭串口后重新启动PID405248，已持续更新到22:20以后。**不要在运行模型时重新打开ESP下载/调试口。** 未修改断流报错与状态清理策略。runtime新增SIGTERM清理。
- 雷达实时页面 `http://127.0.0.1:8767/`，已修复前端WS默认端口为当前页面端口，避免与YOLO8765冲突。浏览器已显示实时事件，截图 `results/radar_wifi_dashboard_20261020.jpg`。
- 已启动原RGB/YOLO服务PID391221并在浏览器选择“动作识别 · YOLO”，页面 `http://127.0.0.1:8765/`；实际预测和新鲜画面证据 `results/radar_wifi_rgb_yolo_live_20261020.json`。服务状态/工作进程仍按原路径host_action/data/runs/action_web_server.json与web_actions_*留存。页面关闭/不轮询15秒后自动停识别，服务仍保留；查看时只开工作台视频，避免原板网页同时占用。
- 整体状态 `results/radar_wifi_full_chain_20261020.json`。热像未连接。未实现跨传感器融合，未评估识别准确率；本次雷达出现raw fall高概率但确认逻辑输出未知/静止候选，不能把界面置信度当准确率。RGB当前未检出人，动作显示不足/未确认，接收帧率有波动，未声称稳定20/30FPS。外部企业微信通知未启用。

## 24. 雷达页面与RGB主题统一（2026-10-22）

用户要求雷达页面与RGB风格相近。仅修改 `project/web_dashboard/index.html`：沿用RGB的#f5f6f3浅灰背景、白色圆角卡片、#254c3e深绿与#d1f184青柠按钮，统一字体、页头、设备标签、边框和间距。实时状态、活动趋势与连接/事件侧栏适配窄屏；保留所有原WebSocket数据绑定ID、模型事件及连接接口，图表配色同步调整。未修改固件、模型或硬件链路。

本次检查时8765、8767均没有服务监听，不沿用10月20日的“正在运行”状态。已启动独立静态样式预览 http://127.0.0.1:18767/ ，进程记录 `results/radar_theme_preview_20261022.json`，页面如实显示离线，不含模拟事件。浏览器已打开新主题，截图 `results/radar_rgb_theme_20261022.jpg`。生产雷达程序下次启动后8767会直接读取新版HTML，无需重新烧录。未启动硬件测试或模型。

## 25. 雷达无需USB上电自启动已验收（2026-10-22）

用户验收标准为雷达断电重启后无需USB即可自动发数。现有固件上电等待CLI，queryDemoStatus实测Sensor State=0，ESP日志bytes/frames=0且UART错误0；不能据此判定杜邦线损坏。ESP的RGB正常，热像本轮已接入并初始化MLX90642固件1.20.0，SDA2/SCL14。

新增 `project/firmware/iwr1843_standalone_autostart/`，保留已验收UART镜像版本和SDK原版恢复镜像。构建成功，新映像SHA256=3734f90d67cd11e915dc93ab04266ca7a8f2467e350155f23fb6c4dda42b597f。CLI单任务内延时2秒并加载profile_motion.cfg的29条命令，错误即停止，USB CLI保持可用；保留UARTA N4/N5、UARTB F14和H14→J5.13镜像，不改ESP固件、不接TX。自动motion约15FPS、只开点云，range_frames=0是预期。电脑原模式切换仍需USB CLI。

新增 `project/radar_standalone_wifi_acceptance.py`，仅从ESP TCP3333收帧，同时按XDS110 R2101050检查雷达USB确实不存在；不打开ESP串口，不发雷达命令，避免串口打开导致ESP复位。cold_boot只有在用户实际确认无USB断电重启并真实收帧后才能通过。编译与烧录不能替代此验收。

状态：已烧录成功（UniFlash META_IMAGE1下载成功，退出0）。用户切回运行模式后只发queryDemoStatus，确认Sensor State=2、Auto-start status=1、新build标识；10秒监听原USB 150帧/1302点，ESP Wi-Fi 149帧/1296点，两路缺口/重复/倒序/解析错误/截断0（监听起点不同，非逐字节对照）。报告 `results/radar_autostart_first_boot_20261022.json`。随后用户确认雷达USB已拔掉、独立5V断电约5秒后重新上电；无USB冷启动验收已通过。

最终报告 `project/results/radar_standalone_wifi_20261022_193251.json`：pass。30.074秒经ESP Wi-Fi TCP3333收到67008字节、450完整帧、1802点（约15FPS），帧号419→868连续；缺口、重复、倒序、无效帧、截断、丢弃字节均0，末尾无残帧。观察全程按sysfs确认雷达XDS110 R2101050不存在，未发送配置/启动/停止命令，未打开ESP下载口。实际断电由用户确认，电脑直接测量USB缺席与实时数据。此次不读取UART硬件错误计数，不将TCP解析零错误等同于UART错误计数已测量。

当前雷达独立5V供电、USB未连接，J5.13→ESP GPIO21与GND共地，ESP通过USB供电并经172.20.10.13:3333转发。雷达保持motion采集运行，测试结束未sensorStop。以后正常SOP2=OFF/SOP1=OFF/SOP0=ON上电约2秒后启动（还需硬件初始化时间），无需电脑CLI。原USB控制/数据功能已在拔USB前查询与监听验证。电脑原模型启动器仍要求USB CLI来配置与切换motion/breathing；本轮未更改该启动器、未运行模型，不声称电脑模型完全无USB启动已实现。

## 26. RGB YOLO 与无USB雷达模型并发测试（2026-10-22）

用户要求ESP摄像头YOLO与雷达同时测试。ESP负责摄像头和GPIO21 UART采集，经Wi-Fi传输；YOLO/动作模型和雷达TCN-LSTM均在电脑运行。没有将YOLO部署到ESP32。沿用当前设备固件与引脚，没有再次烧录或打开ESP下载口。

新增 `project/app/runtime.py` 的 `StandaloneMotionRadar` 与 `--standalone-motion`：只开ESP TCP3333，用同一连接旁路统计完整帧，不打开USB CLI，不发送配置/start/stop，关闭PC程序也不停止雷达。固定motion模式，禁止静止后切到缺少距离像的呼吸配置；原双模式USB控制流程保留。新增 `project/雷达WiFi独立运行.sh` 和 `project/雷达与YOLO并发运行说明.md`。`--link-report`每5秒写 `results/radar_standalone_link_live.json`。新增两项被动控制/模式切换回归，与原传输回归共33项通过（宿主环境socket权限下），日志 `results/radar_standalone_regression_20261022.log`。

RGB现有工作台启动于 http://127.0.0.1:8765/ ，用户关闭原始预览后已选择动作识别。与雷达 http://127.0.0.1:8767/ 两个浏览器页均保留。主机PID/worker/日志见 `results/radar_rgb_concurrent_runtime_20261022.json`；不沿用10月20日PID。YOLO关闭页面/15秒不轮询后自动停止；雷达主机与工作台服务保留运行。未启用企业微信/外部通知，未录制视频。

新增 `project/radar_rgb_concurrent_acceptance.py`，只监听模型WS、工作台状态和同一生产连接诊断文件，不打开硬件串口或竞争雷达TCP连接。640×480首次60秒报告 `results/radar_rgb_concurrent_20261022_194318.json` pass：30/30 YOLO样本新鲜，接收21.3～25.3FPS、平均23.8，检出过人；雷达观测窗口增加904帧、缺口/解析错误增量0、629次模型事件。启动进入窗口之前累计4帧缺口，原因尚未由ESP UART/桥接计数定位，不能声称从启动起零丢帧。

将画质降为320×240作对照。第一次切换未真正应用（UI选择变了但板端仍640×480），随后先暂停预览、等active=false，再POST /mode?mode=fast确认板端320×240，恢复YOLO。后续无需再次烧录；并发已经恢复。最终 `results/radar_rgb_concurrent_20261022_194815.json` pass：60秒观察，30/30 YOLO样本新鲜，接收平均30.76FPS（短窗口估计区间28.65～31.79，并非YOLO推理FPS保证）；诊断时间间隔60.149秒内雷达增加901帧/5154点/167904字节、14.98FPS、625次真实模型WS事件，新增缺口/重复/倒序/无效/截断/推理队列丢帧均0，累计启动缺口仍4。雷达USB全程缺席。

当前保留流畅320×240模式及两路模型运行。真实截图 `results/rgb_yolo_concurrent_20261022.png` 与 `results/radar_model_concurrent_20261022.png`。验证的是采集、Wi-Fi、模型并发输出和窗口内连续性；未评估识别准确率、长期稳定性或跨传感器融合，未验收呼吸检测。
