"""Standalone inference wrapper for the copied TCN-LSTM runtime assets."""

from __future__ import annotations

import pickle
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

    def load_model(self) -> "MotionDetector":
        """Load the Keras model, scaler and label encoder from disk."""
        try:
            from tensorflow.keras.models import load_model
        except ImportError as exc:
            raise ImportError("TensorFlow is required to load the TCN-LSTM model") from exc

        model_path = self.model_dir / "tcn_lstm_model.keras"
        if not model_path.exists():
            model_path = self.model_dir / "tcn_lstm_model.h5"
        scaler_path = self.model_dir / "tcn_lstm_scaler.pkl"
        label_path = self.model_dir / "tcn_lstm_label_encoder.pkl"
        missing = [path for path in (model_path, scaler_path, label_path) if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing motion-model artifact(s): " + ", ".join(map(str, missing)))

        self.model = load_model(str(model_path))
        with scaler_path.open("rb") as file:
            self.scaler = pickle.load(file)
        with label_path.open("rb") as file:
            self.label_encoder = pickle.load(file)

        input_shape = self.model.input_shape
        self.sequence_length = int(input_shape[1])
        self.feature_count = int(input_shape[2])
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
        probabilities = np.asarray(self.model.predict(scaled, verbose=0)[0], dtype=np.float64)
        by_label = {
            str(label): float(probabilities[index])
            for index, label in enumerate(self.label_encoder.classes_)
        }
        result = {name: by_label.get(name, 0.0) for name in self._CLASS_KEYS}
        result["motion_score"] = float(1.0 - by_label.get("normal", 0.0))
        return result
