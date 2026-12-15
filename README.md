# 烟境探生 · 毫米波雷达火灾现场人员生命状态检测与搜救引导系统

基于 IWR1843 毫米波雷达的室内人员状态检测系统，面向火灾浓烟等救援场景：

- **跌倒检测**：TCN-LSTM 四分类（行走/坐下/跌倒/静止）+ 时空证据二次确认，独立测试集录制准确率 99.86%、跌倒召回率 99.4%
- **呼吸检测**：Attention-CNN 处理距离像动态 ROI，误报率 0%（110 样本保留集）
- **空间建模**：静态回波累积为俯视占用栅格，实时绘制房间布局（墙体/家具）并叠加人员位置
- **搜救路线**：确认跌倒后 A* 算法规划最优避障路线，DeepSeek 大模型生成中文搜救简报
- **双端看板**：PyQt5 桌面端 + WebSocket Web 移动端，5 秒判定时效窗口

> 本仓库为第十一届华为 ICT 大赛中国创新赛参赛作品开源版本。

## 系统架构

```
IWR1843 雷达 (UART: CLI 115200 / Data 921600)
   │  TLV1 点云 (x,y,z,velocity) + TLV2 距离像 (128 bin)
   ▼
边缘推理（本项目，Python）
   ├─ 点云特征工程 → TCN-LSTM 动作识别 → 跌倒二次确认
   ├─ 距离像动态 ROI → Attention-CNN 呼吸检测
   ├─ 多普勒空间建模（occupancy_map）→ A* 搜救路线（rescue_planner）
   └─ DeepSeek 搜救简报（rescue_briefing，可选，需 API Key）
   ▼
WebSocket 看板（桌面 PyQt5 + Web 移动端）· RDS 落库 · 企业微信告警
```

## 环境要求

- Python 3.12+
- 依赖见 `requirements.txt`（numpy / PyQt5 / pyserial / tensorflow / torch）
  - 建议 `--motion-backend torch` 使用纯 torch 路径，绕开 TensorFlow DLL 兼容问题
- IWR1843BOOST 雷达（mmWave SDK 03.05 固件），或用 `tools/replay_motion.py` 离线回放无需硬件

## 快速开始

```powershell
pip install -r requirements.txt

# 实时检测（雷达接 COM3/COM4 时；串口按设备管理器实际值修改）
python main.py --motion-backend torch --cli-port COM3 --data-port COM4 --web-port 8765
```

启动后：

1. 桌面看板显示实时状态；浏览器访问 `http://<电脑IP>:8765` 使用移动端看板
2. 人在雷达前走动 → 底部"空间建模"面板逐渐画出房间布局（蓝=墙体家具、红=人员、黄=雷达）
3. 点击绿色"规划搜救路线"按钮（或确认跌倒自动触发）→ 地图上画出绿色 A* 最优路线
4. 点击地图任意位置可修改搜救入口并自动重规划

### 可选配置

| 参数 | 说明 |
|------|------|
| `--motion-model-dir results/motion_retrained_v1` | 使用重新训练的模型目录 |
| `--rescue-entry "0.5,0.5"` | 搜救入口坐标（雷达系米，x 横向 / y 纵深） |
| `--web-port 8765` | Web 看板端口，0 关闭 |
| `--wecom-webhook <URL>` | 企业微信群机器人告警 |
| 环境变量 `DEEPSEEK_API_KEY` 或 `.deepseek_key` 文件 | 启用大模型搜救简报 |

### 离线测试（无需雷达）

```powershell
python tests/test_occupancy_map.py     # 空间建模：墙体积累/动态剔除/边界过滤
python tests/test_rescue_planner.py    # A*：绕缝绕行/封闭墙不可达/空房直线
python tools/replay_motion.py --recording <csv> --output out.csv  # 单录制回放
python tests/test_motion_runtime.py    # 运行时回归
```

## 模型再训练

训练数据为自建毫米波动作数据集（853 条录制 / 62511 帧，fall/normal/sit/walk 四类）。
数据划分、评估指标与复现命令见 `docs/MOTION_TRAINING.md` 与 `results_sample/`。

```powershell
python tools/train_motion.py --raw-dir <数据集目录> --output results/motion_retrained_next --seed 42
```

## 目录结构

```
├── main.py                  # 统一入口（CLI 参数见上）
├── daily_report.py          # 检测记录日报生成
├── app/                     # 核心推理与业务逻辑
│   ├── runtime.py           #   双模式主循环 / 状态机 / 发布
│   ├── motion_pipeline.py   #   点云特征窗口构建
│   ├── fall_confirmation.py #   跌倒二次确认状态机
│   ├── occupancy_map.py     #   多普勒空间建模（占用栅格）
│   ├── rescue_planner.py    #   A* 搜救路线规划
│   ├── rescue_briefing.py   #   DeepSeek 搜救简报
│   └── websocket_server.py  #   WebSocket 看板服务
├── gui/main_window.py       # PyQt5 桌面看板（含场景地图）
├── web_dashboard/           # Web 移动端看板（含地图/路线/简报卡片）
├── resources/               # 预训练模型与雷达配置
│   ├── motion/              #   TCN-LSTM 权重 + 标准化器 + 特征工具
│   ├── breathing/           #   Attention-CNN 权重 + 元数据
│   └── configs/             #   运动模式 / 呼吸模式雷达 cfg
├── tools/                   # 训练 / 评估 / 回放脚本
├── tests/                   # 离线测试（无需硬件）
├── docs/                    # 训练与远程监控文档
└── results_sample/          # 评估报告样例（指标 / 混淆矩阵来源）
```

## 坐标约定

雷达坐标系：原点在雷达，`+x` 右方，`+y` 正前方纵深，量程 4.85 m。
地图栅格 10 cm/格，行 0 为最远纵深。注意：部分 OOB 固件不输出仰角（z 恒为 0），
高度过滤默认关闭，如固件输出真实 z 可在 `SpaceMapConfig.point_height_band_m` 配置。

## 已知限制

- 评估基于现有环境录制划分，缺人员/房间/会话标识，不代表头戴或真实火场性能
- `normal` 类不能解释为"无人"，无人判定走呼吸检测通道
- 路线规划只覆盖雷达已建模障碍物，雷达看不到的遮挡需人工确认

## 开源许可

本项目基于 [MIT License](LICENSE) 开源。预训练模型权重同随仓库以 MIT 许可分发。
依赖的第三方组件（TensorFlow / PyTorch / PyQt5 等）以其各自许可为准。

## 致谢

- TI mmWave SDK 与 IWR1843BOOST 硬件
- 华为云码道 CodeArts 代码智能体（开发过程辅助）
