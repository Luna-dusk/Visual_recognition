"""Train a fresh TCN-LSTM with disjoint recording groups and shared preprocessing."""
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
from resources.motion.preprocessing import MotionSequenceBuilder, PIPELINE_ID
from resources.motion.feature_utils import get_all_feature_names
from tools.evaluate_motion import load_frames, metrics, sha256, write_csv

LABELS = ["fall", "normal", "sit", "walk"]


def split_groups(records, seed):
    """Keep byte-identical recordings together; stratify groups by folder label."""
    rng = np.random.default_rng(seed)
    groups = {}
    for r in records:
        if r["status"] != "ready":
            continue
        if r["sha256"] in groups and groups[r["sha256"]][0]["label"] != r["label"]:
            raise ValueError("Identical data has conflicting labels")
        groups.setdefault(r["sha256"], []).append(r)
    for label in LABELS:
        keys = sorted(k for k, members in groups.items() if members[0]["label"] == label)
        if len(keys) < 7:
            raise ValueError(f"Not enough recording groups for {label}: {len(keys)}")
        rng.shuffle(keys)
        ntest = max(1, round(len(keys) * 0.15))
        nval = max(1, round(len(keys) * 0.15))
        for i, key in enumerate(keys):
            split = "test" if i < ntest else "validation" if i < ntest + nval else "train"
            for r in groups[key]:
                r["split"] = split
    return records


def build_model(keras):
    layers = keras.layers
    inputs = layers.Input((25, 46))
    x = layers.Conv1D(32, 3, padding="causal", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Conv1D(64, 3, padding="causal", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.LSTM(64, return_sequences=True)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(4, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/motion_retrained_v1")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("epochs and batch-size must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty; use another path for a new run")
    os.environ["KERAS_BACKEND"] = "torch"
    # This process uses only Torch. Disable optional TensorFlow discovery so
    # a broken unrelated TensorFlow installation cannot break seeding/saving.
    sys.modules["tensorflow"] = None
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    import keras
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    keras.utils.set_random_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    records, samples, intervals = [], {}, {}
    for directory in sorted(args.raw_dir.iterdir()):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.csv")):
            rows, _ = load_frames(path)
            # Feed even invalid frames to advance the data clock identically to live ingest.
            builder = MotionSequenceBuilder()
            outputs = []
            if directory.name in LABELS:
                for row in rows:
                    keys = ["timestamp", "x_mean", "y_mean", "y_range", "velocity_mean",
                            "velocity_p90", "motion_score", "num_points", "distance_mean", "velocity_y_mean"]
                    frame = {k: float(row[k]) for k in keys if row.get(k) not in ("", None)}
                    outputs.extend(builder.update(frame))
            key = path.relative_to(args.raw_dir).as_posix()
            record = {"recording": key, "label": directory.name, "sha256": sha256(path),
                      "sequences": len(outputs), "split": "excluded",
                      "status": "ready" if outputs else "short_or_invalid" if directory.name in LABELS else "unlabeled"}
            records.append(record)
            if outputs:
                samples[key] = np.stack([o["input"] for o in outputs])
                intervals[key] = [(o["start"], o["end"]) for o in outputs]
    records = split_groups(records, args.seed)
    write_csv(args.output / "split_manifest.csv", records, list(records[0]))
    split_sets = {s: {r["sha256"] for r in records if r["split"] == s}
                  for s in ["train", "validation", "test"]}
    assert not (split_sets["train"] & split_sets["validation"] or
                split_sets["train"] & split_sets["test"] or split_sets["validation"] & split_sets["test"])
    encoder = LabelEncoder().fit(LABELS)
    data, split_records = {}, {}
    for split in split_sets:
        subset = [r for r in records if r["split"] == split]
        split_records[split] = subset
        x = np.concatenate([samples[r["recording"]] for r in subset])
        y = np.concatenate([np.full(r["sequences"], encoder.transform([r["label"]])[0], dtype=np.int64)
                            for r in subset])
        data[split] = (x, y)
    scaler = StandardScaler().fit(data["train"][0].reshape(-1, 46))
    assert scaler.n_samples_seen_ == len(data["train"][0]) * 25
    for split, (x, y) in data.items():
        scaled = scaler.transform(x.reshape(-1, 46)).reshape(x.shape).astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError(f"Nonfinite {split} input")
        data[split] = (scaled, y)
    # No data augmentation: a simple reproducible baseline before additional experiments.
    for name, value in [("tcn_lstm_scaler.pkl", scaler), ("tcn_lstm_label_encoder.pkl", encoder)]:
        with (args.output / name).open("wb") as stream:
            pickle.dump(value, stream)
    print("SPLITS", {s: {"recordings": len(split_records[s]), "sequences": len(data[s][0])} for s in data}, flush=True)
    model = build_model(keras)
    counts = Counter(data["train"][1].tolist())
    class_weight = {c: len(data["train"][1]) / (len(LABELS) * n) for c, n in counts.items()}
    history = model.fit(*data["train"], validation_data=data["validation"],
                        epochs=args.epochs, batch_size=args.batch_size, class_weight=class_weight,
                        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                                   keras.callbacks.CSVLogger(str(args.output / "training_history.csv")),
                                   keras.callbacks.ModelCheckpoint(str(args.output / "tcn_lstm_model.keras"),
                                                                   monitor="val_loss", save_best_only=True)], verbose=2)
    model = keras.models.load_model(args.output / "tcn_lstm_model.keras", compile=False)
    # Freeze the choice of weights using validation loss before accessing test predictions.
    x, y = data["test"]
    outputs = []
    for i in range(0, len(x), args.batch_size):
        outputs.append(keras.ops.convert_to_numpy(model(x[i:i + args.batch_size], training=False)))
    probabilities = np.concatenate(outputs)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=1e-4):
        raise ValueError("Invalid probabilities")
    sequence_truth = list(map(str, encoder.inverse_transform(y)))
    sequence_pred = list(map(str, encoder.inverse_transform(probabilities.argmax(1))))
    rec_rows, seq_rows = [], []
    offset = 0
    for r in split_records["test"]:
        n = r["sequences"]
        average = probabilities[offset:offset + n].mean(0)
        prediction = str(encoder.classes_[average.argmax()])
        rec_rows.append({"recording": r["recording"], "label": r["label"], "prediction": prediction,
                         "correct": prediction == r["label"], "sequences": n,
                         **{f"p_{label}": float(average[j]) for j, label in enumerate(encoder.classes_)}})
        for j in range(n):
            seq_rows.append({"recording": r["recording"], "label": r["label"],
                             "start": intervals[r["recording"]][j][0], "end": intervals[r["recording"]][j][1],
                             "prediction": sequence_pred[offset + j],
                             **{f"p_{label}": float(probabilities[offset + j, k]) for k, label in enumerate(encoder.classes_)}})
        offset += n
    rec_metrics = metrics([r["label"] for r in rec_rows], [r["prediction"] for r in rec_rows])
    seq_metrics = metrics(sequence_truth, sequence_pred)
    write_csv(args.output / "test_recording_predictions.csv", rec_rows, list(rec_rows[0]))
    write_csv(args.output / "test_recording_errors.csv", [r for r in rec_rows if not r["correct"]], list(rec_rows[0]))
    write_csv(args.output / "test_sequence_predictions.csv", seq_rows, list(seq_rows[0]))
    write_csv(args.output / "test_confusion_matrix.csv",
              [{"true_label": label, **dict(zip(LABELS, row))} for label, row in zip(LABELS, rec_metrics["confusion_matrix"])],
              ["true_label"] + LABELS)
    metadata = {"pipeline_version": PIPELINE_ID, "feature_names": get_all_feature_names(),
                "feature_sha256": sha256(ROOT / "resources/motion/feature_utils.py"),
                "preprocessing_sha256": sha256(ROOT / "resources/motion/preprocessing.py"),
                "seed": args.seed, "epochs_requested": args.epochs, "epochs_run": len(history.epoch),
                "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
                "split": "70/15/15 stratified recording groups; identical SHA256 grouped together",
                "raw_dir": str(args.raw_dir.resolve()), "augmentation": "none",
                "backend": "torch", "keras_version": keras.__version__, "torch_version": torch.__version__,
                "numpy_version": np.__version__, "class_order": list(map(str, encoder.classes_)),
                "split_counts": {s: {"recordings": len(split_records[s]), "sequences": len(data[s][0])} for s in data},
                "test_recording_metrics": rec_metrics, "test_sequence_metrics": seq_metrics,
                "artifact_sha256": {name: sha256(args.output / name) for name in
                                    ["tcn_lstm_model.keras", "tcn_lstm_scaler.pkl", "tcn_lstm_label_encoder.pkl"]}}
    (args.output / "motion_meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 按录制划分的运动模型训练报告", "",
             "新模型从随机权重训练，未使用旧模型权重。完整录制按类别分层划分约 70% 训练、15% 验证、15% 测试，同内容哈希的文件归到同一集合。只在训练集拟合标准化器；本次没有数据增强。早停与最佳权重选择只看验证集损失，训练结束后评估保留测试集。", "",
             "缺少人员和采集会话标识，无法保证跨人员、跨房间、跨会话独立；相邻录制仍可能相关。标签来自目录，normal 不能解释为无人。该结果仅是已有环境下的按录制留出评估，不代表头戴或火场性能。", "",
             "## 统一预处理", "",
             "训练与新模型实时路径共用 resources/motion/preprocessing.py：1 秒完整窗口，0.1 秒步长，至少 5 个有效帧，25 个连续有效窗口。没有缺窗时首个输出约需 3.4 秒；大于 0.5 秒的采集间断会重置序列。无新数据不重复推理。", "",
             "原有默认模型仍沿用原路径。通过 --motion-model-dir 指定新模型目录时自动启用新预处理。未实测雷达、GUI、跌倒二次确认或呼吸模块。使用 Keras/PyTorch，未验证 TensorFlow 后端一致性。", "",
             "## 数据划分", "", "| 集合 | 录制数 | 序列数 |", "|---|---:|---:|"]
    for s in data:
        lines.append(f"| {s} | {len(split_records[s])} | {len(data[s][0])} |")
    excluded = Counter(r["status"] for r in records if r["split"] == "excluded")
    lines += ["", f"跳过的录制：{dict(excluded)}。完整分配和哈希见 split_manifest.csv。", "",
              "## 保留测试集结果", "", f"训练运行 {len(history.epoch)} 轮，最佳验证损失对应第 {metadata['best_epoch']} 轮。",
              f"序列准确率：{seq_metrics['accuracy']:.2%}；录制准确率：{rec_metrics['accuracy']:.2%}。",
              "录制分类取各序列预测概率均值的最大类，不等于实时事件确认。", "",
              "| 类别 | 精确率 | 召回率 | F1 | 测试录制数 |", "|---|---:|---:|---:|---:|"]
    for label in LABELS:
        m = rec_metrics["per_class"][label]
        lines.append(f"| {label} | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1-score']:.2%} | {int(m['support'])} |")
    lines += ["", "旧模型已接触哪些录制无法追溯，因此旧模型诊断分数与本次结果不能作为公平的改进幅度比较。", "",
              "## 重复运行", "", "```powershell",
              f"python tools/train_motion.py --raw-dir '{args.raw_dir}' --output 'results/motion_retrained_next' --seed {args.seed}",
              "```", "", "运行环境版本记录于 motion_meta.json。原训练数据和默认模型文件未被修改。",
              "下一步先核查 test_recording_errors.csv 的错误与标签，再采集带人员和会话标识的新数据作为外部测试集。"]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("TEST", {"sequence_accuracy": seq_metrics["accuracy"], "recording_accuracy": rec_metrics["accuracy"]}, flush=True)
    print("REPORT", args.output / "report.md", flush=True)


if __name__ == "__main__":
    main()
