"""Standalone inference wrapper for the copied TCN-LSTM runtime assets."""

from __future__ import annotations

import pickle
import json
import hashlib
import os
from pathlib import Path

import numpy as np


class MotionDetector:
    """Run the trained TCN-LSTM model through a small, GUI-free interface.

    ``predict`` accepts raw (not yet standardised) window features shaped
    ``[25, feature_count]`` or ``[batch, 25, feature_count]``.  It returns
    the probabilities for the requested action classes.  ``motion_score`` is
    derived as ``1 - P(normal)`` because the original classifier has no
    dedicated ``motion_score`` output class.
    """

    _CLASS_KEYS = ("walk", "sit", "fall", "normal")

    def __init__(self, model_dir: str | Path | None = None) -> None:
        project_root = Path(__file__).resolve().parents[1]
        self.model_dir = Path(model_dir) if model_dir else (
            project_root / "resources" / "motion"
        )
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.sequence_length: int | None = None
        self.feature_count: int | None = None
        self.metadata: dict = {}

    def load_model(self) -> "MotionDetector":
        """Load the Keras model, scaler and label encoder from disk."""
        if os.environ.get("KERAS_BACKEND") == "torch":
            from keras.models import load_model
        else:
            from tensorflow.keras.models import load_model

        model_path = self.model_dir / "tcn_lstm_model.keras"
        if not model_path.exists():
            model_path = self.model_dir / "tcn_lstm_model.h5"
        scaler_path = self.model_dir / "tcn_lstm_scaler.pkl"
        label_path = self.model_dir / "tcn_lstm_label_encoder.pkl"
        missing = [path for path in (model_path, scaler_path, label_path) if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing motion-model artifact(s): " + ", ".join(map(str, missing)))

        meta_path = self.model_dir / "motion_meta.json"
        if meta_path.exists():
            from resources.motion.preprocessing import PIPELINE_ID
            from resources.motion.feature_utils import get_all_feature_names
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if self.metadata.get("pipeline_version") != PIPELINE_ID:
                raise ValueError("Unsupported motion preprocessing version")
            if self.metadata.get("feature_names") != get_all_feature_names():
                raise ValueError("Motion feature order differs from training")
            root = Path(__file__).resolve().parents[1]
            for key, relative in [("feature_sha256", "resources/motion/feature_utils.py"),
                                  ("preprocessing_sha256", "resources/motion/preprocessing.py")]:
                digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
                if self.metadata.get(key) != digest:
                    raise ValueError(f"Motion preprocessing changed: {relative}")
            if set(self.metadata["artifact_sha256"]) != {model_path.name, scaler_path.name, label_path.name}:
                raise ValueError("Motion manifest must identify all three artifacts")
            for name, digest in self.metadata["artifact_sha256"].items():
                if name not in (model_path.name, scaler_path.name, label_path.name):
                    raise ValueError("Unexpected artifact in motion manifest")
                if hashlib.sha256((self.model_dir / name).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Motion artifact does not match manifest: {name}")
        self.model = load_model(str(model_path), compile=False)
        with scaler_path.open("rb") as file:
            self.scaler = pickle.load(file)
        with label_path.open("rb") as file:
            self.label_encoder = pickle.load(file)

        input_shape = self.model.input_shape
        self.sequence_length = int(input_shape[1])
        self.feature_count = int(input_shape[2])
        if self.scaler.n_features_in_ != self.feature_count:
            raise ValueError("Motion scaler feature count does not match model")
        if self.model.output_shape[-1] != len(self.label_encoder.classes_):
            raise ValueError("Motion class count does not match model")
        if self.metadata and self.metadata.get("class_order") != list(self.label_encoder.classes_):
            raise ValueError("Motion label order does not match training metadata")
        if set(self.label_encoder.classes_) != set(self._CLASS_KEYS):
            raise ValueError("Motion model must contain exactly walk/sit/fall/normal")
        return self

    def predict(self, input) -> dict[str, float]:
        """Return action probabilities for one raw TCN-LSTM feature sequence."""
        if self.model is None or self.scaler is None or self.label_encoder is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        features = np.asarray(input, dtype=np.float32)
        if features.ndim == 2:
            features = features[None, ...]
        if features.ndim != 3 or features.shape[0] != 1:
            raise ValueError("Motion input must have shape [25, F] or [1, 25, F].")
        if features.shape[1:] != (self.sequence_length, self.feature_count):
            raise ValueError(
                f"Motion input must have shape [1, {self.sequence_length}, {self.feature_count}], "
                f"got {tuple(features.shape)}."
            )

        flat = features.reshape(-1, self.feature_count)
        scaled = self.scaler.transform(flat).reshape(features.shape)
        if not np.isfinite(scaled).all():
            raise ValueError("Motion input contains nonfinite values")
        if os.environ.get("KERAS_BACKEND") == "torch":
            import keras
            import torch
            with torch.inference_mode():
                probabilities = np.asarray(keras.ops.convert_to_numpy(self.model(scaled, training=False))[0], dtype=np.float64)
        else:
            probabilities = np.asarray(self.model.predict(scaled, verbose=0)[0], dtype=np.float64)
        if (probabilities.shape != (len(self.label_encoder.classes_),)
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or np.any(probabilities > 1)
                or not np.isclose(probabilities.sum(), 1.0, atol=1e-4)):
            raise ValueError("Motion model returned invalid class probabilities")
        by_label = {
            str(label): float(probabilities[index])
            for index, label in enumerate(self.label_encoder.classes_)
        }
        result = {name: by_label.get(name, 0.0) for name in self._CLASS_KEYS}
        result["motion_score"] = float(1.0 - by_label.get("normal", 0.0))
        return result
