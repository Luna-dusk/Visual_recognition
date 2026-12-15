# 运动模型训练与离线回放

当前新模型保存在 `results/motion_retrained_v1`，与原模型分开。报告、错误录制、完整划分清单和训练过程均在该目录。训练脚本从随机权重开始，训练、验证、测试按完整录制划分，相同文件内容不跨集合；标准化器仅拟合训练集。人员、房间和采集会话标识缺失，仍需要采集外部测试数据。

## 查看报告

先查看 `results/motion_retrained_v1/report.md` 和 `test_recording_errors.csv`。测试集已经用于本次报告；后续反复根据这些错误调参，会将其变为开发数据，最终成绩应使用新保留的外部测试集。

## 重新训练

在项目根目录执行。每次运行指定新的空输出目录，避免覆盖已有模型与划分记录。

```powershell
python tools/train_motion.py --raw-dir '<本地数据集目录>' --output 'results/motion_retrained_next' --seed 42
```

验证所用解释器为 Python 3.12+。依赖版本记录在 `motion_meta.json` 中；需要 NumPy、scikit-learn、Keras 和 PyTorch。训练和回放进程固定使用 Keras/PyTorch，并关闭可选的 TensorFlow 自动导入，以绕过本机已有的 TensorFlow/Protobuf 冲突，没有修改全局安装。

## 单份录制回放

```powershell
python tools/replay_motion.py --recording '<本地数据集目录>/fall/fall_090.csv' --output 'results/motion_replay_fall_090.csv'
```

该工具不需要雷达连接，使用新模型推理封装及共享预处理；输出每个序列的动作概率。它不执行跌倒事件二次确认。

## 实时接入方式

```powershell
python main.py --motion-model-dir 'results/motion_retrained_v1' --motion-backend torch
```

此命令说明新模型的选择方式，尚未连接雷达实测。现有入口还会加载呼吸模型并启动整套系统；即使运动模型离线验证通过，也不能据此认为呼吸模块已经准备好。

新模型由元数据选择共享预处理：1 秒完整窗口、0.1 秒步长、每窗至少 5 帧、25 个连续有效窗口。大于 0.5 秒的采集间断清空输入历史。默认模型继续采用原有路径。

新路径按采集时间生成输入，批量到达时保留所有帧但只推理最新序列。数据不足时没有动作分类输出，不能解释为无人。跌倒二次确认还包含按次数判断的规则，新的输出节奏可能改变确认延迟，需要单独实测与校准。

后续运行逻辑修复记录见 `results/motion_code_review.md`：径向速度不再当作竖直速度使用，确认使用帧证据时间，疑似跌倒可进入静止观察，断流会中断连续静止计时。模型权重与输入特征保持一致；告警规则需要另外连接雷达验证。

## 验证

```powershell
python -m unittest discover -s tests -v
```

测试覆盖录制隔离、重复时间戳、时间倒退、采集间断、无效窗口，以及批量接收条件下在线和离线模型输入的一致性。
