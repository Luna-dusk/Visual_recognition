"""Evaluate saved motion models on individual recordings, without retraining.

These recordings may have been used to train the saved models. Results are
retrospective diagnostics, not an independent test or a helmet validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from resources.motion.feature_utils import (
    extract_window_features, get_all_feature_names, is_plausible_frame,
)

LABELS = ["fall", "normal", "sit", "walk"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_frames(path):
    # Match train_svm.load_csv_frames used by train_tcn_lstm.py. In particular,
    # velocity_p90 is used by plausibility checking, but not passed to features.
    fields = ["timestamp", "x_mean", "y_mean", "y_range", "velocity_mean",
              "motion_score", "num_points", "distance_mean"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    frames = [{key: float(row[key]) for key in fields}
              for row in rows if is_plausible_frame(row)]
    if any(b["timestamp"] < a["timestamp"] for a, b in zip(frames, frames[1:])):
        raise ValueError(f"Nonmonotonic timestamps: {path}")
    return rows, frames


def make_sequences(frames, feature_names, step=0.1):
    # Training uses 1-second complete windows, >=5 valid frames, 25 windows.
    # Never concatenate recordings, pad short recordings, or add test noise.
    if len(frames) < 10:
        return np.empty((0, 25, len(feature_names)), np.float32), []
    timestamps = np.array([f["timestamp"] for f in frames])
    relative = timestamps - timestamps[0]
    vectors, intervals = [], []
    start = 0.0
    while start + 1.0 <= relative[-1] + 1e-6:
        left, right = np.searchsorted(relative, [start, start + 1.0], side="left")
        window = frames[left:right]
        if len(window) >= 5:
            features = extract_window_features(window)
            vectors.append([features[key] for key in feature_names])
            intervals.append((start, start + 1.0))
        start += step
    if len(vectors) < 25:
        return np.empty((0, 25, len(feature_names)), np.float32), []
    values = np.asarray(vectors, np.float32)
    sequences = np.stack([values[i:i + 25] for i in range(len(values) - 24)])
    spans = [(intervals[i][0], intervals[i + 24][1]) for i in range(len(values) - 24)]
    return sequences, spans


def metrics(truth, predictions):
    from sklearn.metrics import classification_report, confusion_matrix
    matrix = confusion_matrix(truth, predictions, labels=LABELS)
    report = classification_report(truth, predictions, labels=LABELS,
                                   output_dict=True, zero_division=0)
    accuracy = float(np.mean(np.asarray(truth) == np.asarray(predictions))) if truth else None
    return {"count": len(truth), "accuracy": accuracy,
            "confusion_matrix": matrix.tolist(), "per_class": report}


def evaluate(model_dir, sequences, spans, coverage, offsets, out, backend, batch_size):
    import keras
    model_path = model_dir / "tcn_lstm_model.keras"
    scaler_path = model_dir / "tcn_lstm_scaler.pkl"
    label_path = model_dir / "tcn_lstm_label_encoder.pkl"
    model = keras.models.load_model(model_path, compile=False)
    with scaler_path.open("rb") as stream:
        scaler = pickle.load(stream)
    with label_path.open("rb") as stream:
        encoder = pickle.load(stream)
    classes = list(map(str, encoder.classes_))
    if set(classes) != set(LABELS):
        raise ValueError(f"Unexpected model classes: {classes}")
    if tuple(model.input_shape[1:]) != sequences.shape[1:]:
        raise ValueError(f"Model/input mismatch: {model.input_shape} / {sequences.shape}")
    if scaler.n_features_in_ != sequences.shape[-1] or model.output_shape[-1] != len(classes):
        raise ValueError("Scaler or output dimensions do not match")
    scaled = scaler.transform(sequences.reshape(-1, sequences.shape[-1])).reshape(sequences.shape)
    if not np.isfinite(scaled).all():
        raise ValueError("Nonfinite scaled features")
    probabilities = []
    for start in range(0, len(scaled), batch_size):
        value = model(scaled[start:start + batch_size], training=False)
        probabilities.append(keras.ops.convert_to_numpy(value))
    probabilities = np.concatenate(probabilities)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Invalid model probabilities")
    sequence_rows, recording_rows = [], []
    for record in coverage:
        path = record["recording"]
        if path not in offsets:
            continue
        first, last = offsets[path]
        probs = probabilities[first:last]
        labels = [classes[i] for i in probs.argmax(axis=1)]
        for i, predicted in enumerate(labels, first):
            sequence_rows.append({"recording": path, "label": record["label"],
                                  "start_s": round(spans[i][0], 4), "end_s": round(spans[i][1], 4),
                                  "prediction": predicted, "correct": predicted == record["label"],
                                  **{f"p_{c}": float(probabilities[i, j]) for j, c in enumerate(classes)}})
        mean = probs.mean(axis=0)
        prediction = classes[int(mean.argmax())]
        recording_rows.append({"recording": path, "label": record["label"],
                               "prediction": prediction, "correct": prediction == record["label"],
                               "sequences": last - first,
                               "sequence_accuracy": labels.count(record["label"]) / len(labels),
                               **{f"p_{c}": float(mean[j]) for j, c in enumerate(classes)}})
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("sequence_predictions", sequence_rows), ("recording_predictions", recording_rows)]:
        write_csv(out / f"{name}.csv", rows, list(rows[0]))
    errors = [r for r in recording_rows if not r["correct"]]
    errors.sort(key=lambda r: max(r[f"p_{c}"] for c in classes), reverse=True)
    write_csv(out / "recording_errors.csv", errors, list(recording_rows[0]))
    result = {
        "evaluation_type": "retrospective_recording_diagnostic_not_independent_test",
        "backend": backend, "keras_version": keras.__version__,
        "model_dir": str(model_dir),
        "artifact_sha256": {p.name: sha256(p) for p in [model_path, scaler_path, label_path]},
        "class_order": classes, "recording_aggregation": "mean sequence probabilities",
        "sequence_metrics": metrics([r["label"] for r in sequence_rows], [r["prediction"] for r in sequence_rows]),
        "recording_metrics": metrics([r["label"] for r in recording_rows], [r["prediction"] for r in recording_rows]),
    }
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="Original mmwave_fall root containing dataset/raw and models")
    parser.add_argument("--output", type=Path, default=ROOT / "results/motion_baseline")
    parser.add_argument("--backend", choices=["torch", "tensorflow"], default="torch")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    os.environ["KERAS_BACKEND"] = args.backend
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if args.backend == "torch":
        import torch
        torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    names = get_all_feature_names()
    source_features = args.source_root / "scripts/feature_utils.py"
    if sha256(source_features) != sha256(ROOT / "resources/motion/feature_utils.py"):
        raise ValueError("Original and deployment feature code differ; review before evaluation")
    coverage, arrays, spans, offsets = [], [], [], {}
    raw = args.source_root / "dataset/raw"
    for directory in sorted(raw.iterdir()):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.csv")):
            rows, frames = load_frames(path)
            item = {"recording": path.relative_to(raw).as_posix(), "label": directory.name,
                    "sha256": sha256(path), "raw_frames": len(rows), "valid_frames": len(frames),
                    "duplicate_timestamps": sum(b["timestamp"] == a["timestamp"] for a, b in zip(frames, frames[1:])),
                    "valid_duration_s": frames[-1]["timestamp"] - frames[0]["timestamp"] if frames else 0,
                    "sequences": 0, "status": "unlabeled_directory"}
            if directory.name in LABELS:
                x, intervals = make_sequences(frames, names)
                item["sequences"] = len(x)
                item["status"] = "evaluated" if len(x) else "insufficient_valid_windows"
                if len(x):
                    offsets[item["recording"]] = (len(spans), len(spans) + len(x))
                    arrays.append(x)
                    spans.extend(intervals)
            coverage.append(item)
    write_csv(args.output / "data_manifest.csv", coverage, list(coverage[0]))
    if not arrays:
        raise ValueError("No complete sequences; inspect data_manifest.csv")
    sequences = np.concatenate(arrays)
    print(f"Recordings={len(coverage)}, sequences={len(sequences)}, shape={sequences.shape}", flush=True)
    results = {}
    for name, directory in [("deployment", ROOT / "resources/motion"),
                            ("legacy", args.source_root / "models")]:
        print(f"Evaluating {name}: {directory}", flush=True)
        results[name] = evaluate(directory, sequences, spans, coverage, offsets,
                                 args.output / name, args.backend, args.batch_size)
        print(name, results[name]["recording_metrics"]["accuracy"], flush=True)
    lines = ["# 运动模型离线诊断报告", "",
             "本次在已有录制上评估现成模型，没有重新训练或覆盖模型。原训练数据划分清单缺失，录制可能参与过训练，因此以下结果不是独立测试成绩，也不能代表头戴或烟雾环境性能。", "",
             "## 评估方法", "",
             "每个 CSV 单独处理，不拼接录制、不补齐短录制、不做数据增强。沿用旧训练脚本的有效帧过滤与特征顺序；1 秒窗口、0.1 秒步长、每窗至少 5 帧、连续 25 个有效窗口组成输入。没有缺窗时覆盖约 3.4 秒。各模型使用各自目录中的标准化器和标签编码器。", "",
             "这是训练预处理方式的离线诊断，不是实时系统回放。当前 app/motion_pipeline.py 的实时步长为 0.05 秒、每窗至少 3 帧，且窗口锚定最新数据，和训练脚本存在差异。录制标签只来自文件夹，未核实每个时间段的动作；normal 也不能直接解释为无人。", "",
             f"运行后端：Keras / {args.backend}。未验证与 TensorFlow 后端的数值一致性，未运行跌倒二次确认或呼吸检测。", "",
             "## 数据覆盖", "", "| 类别 | 录制数 | 可评估录制 | 序列数 |", "|---|---:|---:|---:|"]
    for label in LABELS + ["unk"]:
        subset = [r for r in coverage if r["label"] == label]
        lines.append(f"| {label} | {len(subset)} | {sum(r['status'] == 'evaluated' for r in subset)} | {sum(r['sequences'] for r in subset)} |")
    lines += ["", "短录制不参与分数统计，不能将跳过视为预测正确。unk 未使用文件名猜测真实标签，因此不计入分类指标。重复时间戳保留并在清单中计数。", "",
              "## 模型结果", "", "录制级结果为该录制全部序列预测概率的平均值取最大类；它是诊断汇总，不是实时事件判定。召回率采用录制级结果。", "",
              "| 模型 | 序列准确率 | 录制准确率 | fall 召回率 | normal 召回率 | sit 召回率 | walk 召回率 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        seq, rec = result["sequence_metrics"], result["recording_metrics"]
        values = [seq["accuracy"], rec["accuracy"]] + [rec["per_class"][label]["recall"] for label in LABELS]
        lines.append(f"| {name} | " + " | ".join(f"{v:.2%}" for v in values) + " |")
        matrix = rec["confusion_matrix"]
        write_csv(args.output / name / "confusion_matrix.csv",
                  [{"true_label": label, **dict(zip(LABELS, row))} for label, row in zip(LABELS, matrix)],
                  ["true_label"] + LABELS)
    lines += ["", "## 原训练脚本需要调整的地方", "",
              "- 同类录制先拼接，再切窗口，产生跨录制的人工样本。", 
              "- 高度重叠的序列随机划分，相邻数据可能同时出现在训练和评估集合。",
              "- 噪声增强先于划分，原样本与增强样本可能跨集合。",
              "- 标准化器先拟合全部数据，再划分，评估信息进入预处理。",
              "- X_test 同时用于早停、学习率调整和最终评估，不能视为独立测试集。",
              "- 数据增强未固定 NumPy 随机种子，无法仅凭 random_state=42 重建原划分。", "",
              "## 下一步", "",
              "1. 在 recording_errors.csv 中复核高置信度错误录制，检查整段标签是否准确。",
              "2. 确认旧工程与部署工程模型版本来源。权重、标准化器、标签编码器应成套归档，哈希记录见 metrics.json。",
              "3. 重新训练时先按人员、场景或完整录制划分训练、验证、测试集，再在各集合内切窗口；只在训练集拟合标准化器和做增强。保留独立测试集。",
              "4. 统一训练和部署的窗口规则，再采集头戴停稳、转头和行走条件的数据用于单独评估。", "",
              "## 输出文件", "",
              "- data_manifest.csv：全部录制哈希、有效帧、时长及跳过原因。",
              "- deployment / legacy：分别保存完整预测、错误录制、混淆矩阵和指标。"]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report: {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
