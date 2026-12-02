# RGB 动作识别与热成像人体存在检测

2026-12-02：网页工作台新增“现场助手”对话面板，`action_web_server.py` 新增 `POST /ai/chat` 与 `GET /ai/status`，由电脑代理 DeepSeek，安卓 App 共用同一接口。使用前设置环境变量 `DEEPSEEK_API_KEY`，或把 Key 写入同目录 `.deepseek_key`（已加入 `.gitignore`）；安卓真机访问时用 `--host 0.0.0.0` 启动。对话会附带客户端提供的传感器摘要，截图需用户手动添加后才发送。

2026-10-17 新增：独立 RGB 视频识别、ByteTrack 人物跟踪，以及 MIT TSM 视频预训练迁移比较。实施状态、自动训练队列和使用方法见 [跟踪与视频迁移训练](docs/reports/跟踪与视频迁移训练_20261017.md)。这些是实验入口，不能据此认定已达到验收标准。

用户确认目标为总体≥95%、七类召回各≥90%、未知计错。新增 TSM 后的8组自动特征融合续训，记录见 [持续优化](docs/reports/持续优化_95_90_20261017.md)，独立排队，不改动现有训练。

2026-10-17 合并训练已完成：`new_sources` 的 214 个媒体全部核对（170 个进入准备、44 个明确排除），并合并 XRF55、HMDB51 与既有可用素材。实际训练使用 419 张 RGB 姿态图像、10,943 个时序窗口；原素材、旧模型保留。

- 最新完整结果：[合并训练报告](docs/reports/合并训练报告.md)。RGB 测试图像准确率 62.2%（仅站/坐/蹲三类有测试样本）；时序可用窗口准确率 59.8%，全部单一标签片段将未知计错后为 17.8%。这些结果不代表 ESP32 或火场成功率。
- 新权重：`data/runs/merged_rgb_20261017/weights/best.pt`（8 类姿态）和 `data/runs/merged_temporal_20261017/action_baseline.pt`（12 类时序动作）。两者分别输出，未训练融合决策器。
- 离线入口：`python predict_merged_actions.py --source '/绝对路径/视频.mp4' --jsonl 'data/runs/merged_training_20261017/新预测.jsonl'`。按人物框裁剪补黑，不使用旧 DarkAct 版本的 gamma 预处理。RGB 姿态仅要求单个人物框；骨架不足时只有骨架动作输出 unknown，不判为无人。
- 训练代码：`prepare_merged_actions.py`、`train_merged_rgb.py`、`train_merged_temporal.py`；总流程入口 `run_merged_training.py` 会保留已完成实验。来源、排除原因、分组和权重哈希见新报告目录；罕见姿态仍缺独立人物测试。

下文保留采集工具与历次实验记录，旧实验的局限与数字对应各自当时的数据。

2026-10-16：从现有 ESP32-S3 + OV2640 + MLX90642BCB 接口开始采集数据。已有采集、RGB/热成像回放、时间段标注、普通视频检查、姿态序列提取与第一轮时序分类训练工具。首轮 RGB 实验模型已训练并完成离线推理检查，但验证表现差，尚不能用于实际识别。热成像人体存在模型尚未训练。

## 架构与本机情况

用户已确认第一阶段采用 ESP32 采集、电脑识别，当前真实板子 IP 为 `172.20.10.13`（最初提供的 `192.168.1.123` 超时）。

- RGB：YOLO Pose 提取关键点，按同一人组织视频序列，再训练小型时序分类器。先验证预训练姿态模型，再决定是否微调 YOLO。趴卧、遮挡等关键点失效场景需单独评估，必要时增加人体图像特征。
- 热成像：原始 32×24 温度阵列用于单独的人体存在模型；收集有人、无人和暖物体等负例，再考虑与 RGB 融合。单一高温阈值不能等价为有人。
- RGB 与热成像视场可能不同，固定安装后要核对重叠范围；接收时间只支持近似配对，不代表同一曝光时刻，也不能自动把 RGB 人框映射到热成像像素。
- 本机用户报告 16GB 内存；主机环境实测 NVIDIA GeForce RTX 4060 Laptop GPU、8188 MiB 显存、驱动 580.178.04，PyTorch 2.13.0+cu130 的 CUDA 可用且检测到 1 块 GPU。受限工具环境中 `nvidia-smi` 和 CUDA 失败，不能据此判定主机驱动损坏。当前 Conda Python 为 3.14，已装 PyTorch/Ultralytics/OpenCV。采集不依赖这些包，可先运行。

文档中热成像版本记录有历史差异，HANDOFF 中存在用户确认约 12 FPS 的记录，当前仍应通过实际板子状态核验；不把历史固件尺寸或模拟测试当作本次实测。

## 1. 录制第一段数据

固定摄像头，确保全身和地面可见，人物位于 RGB 与热成像共同覆盖区域。先在现有网页选择合适画质，再暂停预览，避免多个 RGB 流连接；本工具不修改 ESP 固件或摄像头模式。先做一段 20 秒站立静止链路测试。

将示例 IP 替换为真实地址：

```bash
cd /home/violet/esp/Visual_recognition/host_action
/usr/bin/python3 dataset_tool.py record \
  --board http://172.20.10.13 \
  --subject p01 --session day01_room01 \
  --action standing_still --seconds 20 \
  --scene room01 --distance-m 2
```

默认同时采集热成像，按请求起点最多 10 次/秒、串行请求，不重复保存相同 sequence。热成像失败记录在文件中，不阻止 RGB 保存；默认要求两路至少各有一帧才返回成功。部分热成像错误会提示复核，不能仅凭退出码认定整段数据合格。只采 RGB 时显式加 `--no-thermal`。Ctrl+C 保留已采集的数据并标记 interrupted，网络中断标记 failed，不自动重连跨越长空白。

每段输出独立目录，不覆盖既有片段：

```text
data/raw/p01/day01_room01/日期时间_随机ID/
  metadata.json           # 设备、人物、场景、距离、帧数和录制状态
  rgb/000000.jpg ...      # 接收到的原始 JPEG，不二次压缩
  rgb.jsonl               # 每帧相对接收时间、Unix 纳秒时间、文件名
  thermal.jsonl           # 请求/接收时间与原始温度阵列、sequence、age_ms
  thermal_errors.jsonl    # 缺席、HTTP 503、非法帧、序号回退等
  annotations.json       # 人工时间段标签；初始为空
```

JPEG 起止标记检查不等于完整图像解码验证，录制后应回放检查。时长在帧之间判断，网络读取可能超过目标时长；socket timeout 是单次无进展超时。所有相对时间以本次录制开始为零点，属于电脑接收时间，包含传输影响。`age_ms` 是热成像帧在 ESP 上的年龄，不是两路同步误差。不要将不均匀帧直接当固定 30 FPS 使用，后续应按时间戳采样并处理断流缺失。

## 2. 回放并标注

使用已安装 OpenCV 的 Python，在桌面终端运行。把路径替换为录制结束打印的目录：

```bash
python3 dataset_tool.py play data/raw/p01/day01_room01/实际片段目录 --thermal
```

空格暂停，`a`/`d` 前后逐帧，`q` 退出。画面 `t` 是标注时间。`--thermal` 显示接收时间相差不超过 0.5 秒的最近热成像帧、温度范围、接收时差和帧年龄；无邻近帧时显示空面板。这只是近似配对，不代表曝光同步。热图色阶逐帧归一化，不根据颜色自动判断有人。只有 RGB 时省略 `--thermal`。热成像标签保持 unknown，直到通过热成像回放和采集现场记录独立确认。`--action` 录制参数只表示计划采集的动作，不自动生成训练真值。

例如人工确认 2.0~17.0 秒确实站立静止：

```bash
/usr/bin/python3 dataset_tool.py label data/raw/p01/day01_room01/实际片段目录 \
  --start 2 --end 17 --action standing_still --rgb-presence present
```

该时间段必须位于最后一个 RGB 帧时间以内；重复/重叠时间段会被拒绝。需要修订时先编辑对应 `annotations.json`，不要重复添加。未标注时间段不参加监督训练。`reviewed=true` 只表示已录入人工确认的段，不表示全片覆盖或质量合格。每个片段首版只允许一名受试者；多人时需要逐人跟踪 ID 标注，当前格式未覆盖。

动作定义：

| 标签 | 含义与采集注意 |
| --- | --- |
| standing_still | 站立并保持基本静止；准备动作和走入画面不标此类 |
| running | 跑步，记录原地跑/移动跑等具体情况于 note |
| falling | 失衡到倒地的过程；倒地后静止另标。仅在安全软垫和辅助下模拟，不要求真摔 |
| prone_still | 俯卧并保持静止；仰卧、侧卧先归 other 并注明 |
| squatting | 当前定义为保持蹲姿；下蹲/起立过程归 other，后续可扩类 |
| curled_up | 用户确认的“卷腹”：蜷缩身体、手放腹部的可见姿态；不推断疼痛或健康状态 |
| squatting_cycle | 反复下蹲动作周期，与保持蹲姿的 squatting 分开 |
| walking / sitting / bending | 走路 / 坐姿 / 弯腰，可按需要细分；首轮未训练真人弯腰 |
| crunch | 保留的健身卷腹标签，本次目标与首轮模型不使用此类 |
| other | 走路、坐下、弯腰、主动躺下、起身等易混淆动作 |
| no_person | RGB 无人，必须同时传 `--rgb-presence absent`；热成像是否有人需单独确认 |
| unknown | 无法判断的片段，不强制分进已知动作类别 |

`--rgb-presence` 与 `--thermal-presence` 分别可选 present/absent/unknown。两路视场不同，不能互相自动复制标签。标注依据不足时保持 unknown。

## 3. 采集批次与训练顺序

1. 先采一段站立数据检查两路帧数、负温度/单位、RGB 清晰度、全身覆盖和网络间隔。
2. 第一轮作为流程试验，每个目标动作先采 10~20 段、每段约 10~20 秒；这不是足够获得最终准确率的保证。动态动作保留准备、动作、结束的全过程，人工再标时间段。
3. 加入 other 与无人背景；热成像收集无人暖物体、暖物体旁有人、不同距离与遮挡等样本。先用安全日常场景，不为采集数据制造火灾。
4. 尽量覆盖多名受试者、多天、不同衣着、场景、角度、距离；同一人连续重复 100 次不等于覆盖不同人。subject 和 session 必须如实填写。
5. 按人物或独立场景/拍摄批次分训练、验证、测试；同一段视频及相邻帧不得跨集合。只有一人/一个场景时，只能验证该设置，不能宣称跨人泛化。
6. 用预训练 YOLO Pose 提取序列；先训练小型时序分类器，记录各类 precision/recall/F1、混淆矩阵；摔倒另测事件召回、每小时误报和检测延时，实时测试关注实际 FPS 与延迟。
7. 热成像模型独立评估热背景下的漏检/误报，再做融合。32×24 热阵列有空间分辨率限制，火场烟雾、热背景、遮挡与传感器工作条件需专门验证。普通房间效果不能证明火场可用，研究原型不作为救援判断依据。

## 当前验证与下一步

2026-10-16：最初访问 `192.168.1.123` 超时；用户纠正为 `172.20.10.13` 后访问成功。RGB 状态为 clear、640×480、设备发送侧约 20.6 FPS；热成像 ready、continuous、refresh_hz=16、设备采集侧约 15.0 FPS、errors=0、FW 1.20.0。这些不是电脑接收 FPS。

用户暂停网页并授权 5 秒测试后，真实保存目录为 `data/raw/unassigned/connectivity_20261016/20261016T103541Z_5665c4a0/`：78 帧 RGB，全部可解码为 640×480；首末帧之间的 RGB 接收率约 16.54 FPS，接收间隔中位数 42.52ms、最大 271.85ms；16 帧唯一热成像、请求错误 0，最大帧年龄 67ms。同步拉取时热成像接收约 3 FPS，不能误称为已接收到 15 FPS。完整记录见片段 `metadata.json`、`validation.json`，5 秒样本不证明长期稳定性。测试画面为上半身近景，需调整为全身入镜后才能正式采集动作。该段 action=unknown，不作为动作训练真值。

CUDA 可用性已核实，并已下载官方 `weights/yolo26n-pose.pt`（约 7.5MB）；空白图 GPU 推理成功，结果记录于 `environment_check.json`。此检查不代表动作识别效果或模型训练完成。

协议与数据保存测试涵盖原始 JPEG 保留、截断/超长/重复头部拒绝、温度形状/非有限值检查、热成像重复帧去重与失败记录、断流保留已保存 RGB 与 failed 状态、标签冲突/重叠拒绝：

```bash
cd /home/violet/esp/Visual_recognition/host_action
/usr/bin/python3 -m unittest -v test_dataset_tool
```

已有真实连接测试数据和首轮 RGB 时序分类实验模型；热成像模型尚未训练，GUI 回放、长期双路传输和 ESP32 实拍动作效果尚未验证。新增素材与训练结果见下节。

## 4. 提取关键点（不等于动作分类）

使用能够访问 GPU 的普通主机终端运行：

```bash
cd /home/violet/esp/Visual_recognition/host_action
YOLO_CONFIG_DIR="$PWD/.cache/ultralytics" python3 extract_pose.py \
  data/raw/p01/day01_room01/实际片段目录 --device 0
```

输出 `pose.npz` 与 `pose_summary.json`，保留原始像素坐标、每个关键点的置信度、人框、每帧检测人数及接收时间戳；不提前去除整体运动信息。零人或多人帧保留为缺失，不随意挑人接成同一条轨迹。single_person 只表示检测到一个人，不代表所有关节点可靠；遮挡/低置信度仍需处理。当前首版采集单人；要支持多人，后续需跟踪与逐人标签。只用经过人工确认的时间段训练，不给连接测试自动赋予动作类别。

参考：[Ultralytics Pose](https://docs.ultralytics.com/tasks/pose/)、[动作识别介绍](https://www.ultralytics.com/glossary/action-recognition)、[Melexis MLX90642 人体存在检测](https://www.melexis.com/en/product/library-people-detection/library-people-detection)。厂商人体检测演示不等于本项目火场性能。

## 5. 用户视频与首轮实验结果

素材源目录：`/home/violet/桌面/yolo素材文件`，38 个视频、9 个文件夹。检查输出：`data/reviews/all_videos_20261016/`。所有原视频未修改。完整结果见该目录的 `检查与首轮训练报告.md`。

首轮使用预训练 `yolo26n-pose.pt` 提取人体关键点，保持 YOLO 参数不变，训练小型时序卷积分类器。输入为按视频时间戳采样的约 2 秒姿态窗口，8 类：站立静止、跑步、模拟摔倒过程、趴卧静止、蜷缩、下蹲周期、坐姿、走路。动画、解码长度存疑、画面编辑复杂、标签存疑或背景多人未跟踪的视频暂不进入训练。仍需检查源视频的人员与原始拍摄批次，当前只能保证视频文件不跨训练/验证集。

候选 25 段，2 段因人体提取不足而没有生成合格窗口，最终 23 段贡献样本，15 段用于训练、8 段用于验证。843 个训练窗口、210 个验证窗口；同一视频内窗口重叠，不能视为 1053 个独立样本。标注时间来自人工抽样检查，为首轮实验区间，并非精确逐帧真值。摔倒训练和验证分别只有 1 个合格窗口，不能据此评价真实事件性能。

实验结果：验证窗口准确率 54.76%、macro F1 0.2359，按验证视频多数投票仅 2/8 正确；8 类中只有蜷缩和下蹲周期在本次验证集中被正确识别。验证集还被用于选择 checkpoint，没有独立测试集。因此首轮模型仅证明处理/训练/加载流程可运行，**不作为可用动作识别模型交付，不直接接入实际告警**。这组结果不足以确定单一根因：素材量少、视角变化、人体遮挡、标注区间和姿态特征的局限都需后续检查。不能从训练集效果推断实际识别准确率。

- 权重：`data/runs/first_baseline_20261016/action_baseline.pt`
- 分类指标/混淆矩阵：`data/runs/first_baseline_20261016/metrics.json`
- 训练曲线数值：`data/runs/first_baseline_20261016/history.json`
- 视频与区间/划分清单：`data/reviews/all_videos_20261016/training_manifest.json`
- 实际姿态序列与窗口数量：`data/prepared/first_baseline_20261016/prepared.json`
- 已对未参与训练的背面站立原视频完成一次离线推理，保存 29 条实验预测：`data/runs/first_baseline_20261016/held_out_back_standing_predictions.jsonl`。流程检查不等于预测正确。

复现实验使用新输出目录，防止覆盖：

```bash
cd /home/violet/esp/Visual_recognition/host_action
YOLO_CONFIG_DIR="$PWD/.cache/ultralytics" python3 prepare_training.py \
  data/reviews/all_videos_20261016/training_manifest.json \
  --output data/prepared/new_experiment --device 0
python3 train_action.py data/prepared/new_experiment \
  --output data/runs/new_experiment --device cuda:0
```

离线检查某个视频，输出 uncalibrated_softmax，阈值未做校准，不作为可靠概率：

```bash
YOLO_CONFIG_DIR="$PWD/.cache/ultralytics" python3 predict_action.py \
  --source /绝对路径/视频.mp4 \
  --checkpoint data/runs/first_baseline_20261016/action_baseline.pt \
  --jsonl data/runs/first_baseline_20261016/new_video_predictions.jsonl \
  --device cuda:0
```

接下来的数据重点：真实 RGB 弯腰、无人/干扰背景、更多不同视角的摔倒及趴卧、全身可见的蜷缩，以及来自实际 ESP32 摄像头的各类样本。补充原始热成像温度数据后再开始热成像模型。后续保持视频隔离评估，并增加独立场景测试集。

### 同一划分的第二版对照实验

第二版去掉面部关键点，在训练集加入镜像（同时交换左右关节）、轻微关键点扰动与随机缺失。视频划分、标注区间和窗口数量不变。结果保存在 `data/runs/body_augmented_20261016/`，验证窗口准确率 58.57%、macro F1 0.2798，按 8 段视频多数票为 4/8 正确。验证中的坐姿仍全部误判为摔倒，跑步误判为走路，站立、趴卧也未正确识别。仅有小幅变化，仍不具备实际使用要求。

第二版实验权重：`data/runs/body_augmented_20261016/action_baseline.pt`。推理程序会根据 checkpoint 内的 feature_mode 应用同样的去面部处理。已对背面站立验证视频完成离线加载/输出流程检查。两轮都使用验证集选择 checkpoint，并根据第一轮的验证现象设计了第二轮，结果属于探索性实验，没有独立测试性能结论。

复现第二版时在 `train_action.py` 命令中添加 `--body-only --augment`，并指定新的输出目录。13 项已有协议/时序测试及新增镜像、去面部特征测试共 15 项通过；这些软件测试不证明动作识别效果。详细类别指标、素材清单及后续数据要求见 `data/reviews/all_videos_20261016/检查与首轮训练报告.md`。


## 静态姿态原型（2026-10-16）

使用39张AI姿态图片进行初步人工审阅，排除7张不符合侧卧蜷缩的仰卧屈膝图，另有6张人体检测结果暂不适合当前严格单人关键点流程。实际训练使用26张AI图片和9段真人训练视频中的105帧。

本轮训练冻结YOLO26n-pose，仅训练52维身体关键点特征到六种静态姿态的小型分类网络。输出为standing、squatting、sitting、bending、prone、curled_up。单张姿态不证明静止、摔倒过程、跑步或走路。

- 新权重：`data/runs/static_posture_20261016/static_posture.pt`，配合`weights/yolo26n-pose.pt`使用。
- 完整报告：`docs/reports/训练与验证报告.md`。
- 原图逐项审阅：`data/reviews/pose_images_20261016_v3/reviewed_manifest.json`。
- 训练图片、特征和来源：`data/prepared/static_posture_20261016/`。
- 图片和离线视频推理：`predict_posture.py`；参数示例见训练报告，JSONL输出不覆盖已有文件。

在此前已用于时序模型开发的4段真人诊断视频上，各抽12个有效单人关键点帧，共48帧，原始类别正确36帧；背面站立12帧全误判为坐姿。此结果仅覆盖四类，不是六类准确率或独立最终测试。按未校准softmax阈值0.7，正确且被接受的帧只有24/48，仍有高分误判。弯腰和蹲姿缺少真实标注诊断，六类以外姿态也可能被高分误判。

静态原型与已有连续动作模型独立保存。本轮仅运行已有离线文件，没有连接或录制ESP32，未训练热成像有人判断，也未验证GUI显示。22项相关代码测试通过，不能据此证明识别性能可靠。

## 公开原始数据（2026-10-17）

原始下载、解压数据和校验清单统一保存在 `data/external/`；详细来源、许可、文件统计及使用限制见 `data/external/README.md`。

- UR Fall：100 个 RGB 序列、14,932 张 PNG 原始帧、142 个配套 CSV，压缩包大小和 CRC 已检查，逐文件 SHA256 已保存。2026-11-03 清理了解压副本以省 5.4 GiB，官方 100 个 ZIP 保留且逐个校验通过；需要原始帧时运行 `data/external/urfall/restore_extracted.py`（不联网）。
- DarkAct：27 类，12,778 段 RGB + 12,778 段热成像视频，全部下载并解压；发布者 SHA256 匹配，配对完整；54 个分类别抽样视频可解码。
- MLX90640：9 组原始温度数据和对应的 3,108 帧标签；下载和解压完成，未加载 joblib、未运行仓库代码，数据许可待核实。
- NTU RGB+D 120：需官方账号申请审核，RGB 全集约 260 GB，未下载。

下载阶段仅保存和核对原始素材；随后的训练见下一节。仍需补充实际 ESP32 视角与“侧卧蜷缩手放腹部”的真实素材。

### 随后的公开数据训练（2026-10-17）

根据后续“拉取之后训练模型”的要求，已完成两轮训练，完整报告为 `docs/reports/训练报告.md`，模型索引为同目录的 `model_index.json`。

- 五类 RGB YOLO26n-cls：`data/runs/darkact_yolo26n_cls_20261017/weights/best.pt`。使用 8,727 张公开视频关键帧，按文件名日期分组；留出视频分类正确率只有 21.86%，尚不具备实用效果。推理必须使用 `rgb_classification.prepare_rgb`，离线入口为 `predict_rgb_classifier.py`。
- 摔倒时序模型：`data/runs/urfall_tcn_20261017/action_baseline.pt`。固定 YOLO Pose，训练 1.5 秒窗口的身体骨架时序分类器；留出测试 5 段摔倒检出 3 段、8 段日常活动误报 2 段，不能用窗口准确率 96.81% 代替整体表现。沿用 `predict_action.py`，它现可按 checkpoint 使用 16 步或旧版 20 步窗口。
- 旧静态六类模型保持原样。热传感器模型仍未训练，未连接或录制 ESP32。26 项软件测试通过，新模型均完成离线推理流程检查。

新权重为实验结果，未替换旧模型或部署。后续需要补实际 ESP32 视角的真人动作素材。
