"""Thin inference wrapper for the existing Attention-CNN breathing model.

The original model architecture and preprocessing code remain untouched.  The
caller supplies the already-built dynamic-ROI tensor used during training.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class BreathingDetector:
    """Run the existing Attention-CNN model through a GUI-free interface.

    ``predict`` accepts one normalised ROI tensor shaped ``[2, 64, 7]`` or a
    one-item batch shaped ``[1, 2, 64, 7]`` and returns the sigmoid breathing
    probability.  Dynamic ROI tracking and tensor construction intentionally
    remain outside this thin model wrapper.
    """

    def __init__(self, model_dir: str | Path | None = None) -> None:
        project_root = Path(__file__).resolve().parents[1]
        self.model_dir = Path(model_dir) if model_dir else (
            project_root / "resources" / "breathing"
        )
        self.model = None
        self.metadata: dict = {}
        self.device = None
        self.input_shape: tuple[int, int, int] | None = None

    def load_model(self) -> "BreathingDetector":
        """Load the existing PyTorch state dictionary and its metadata."""
        try:
            import torch
        except ImportError as exc:
            raise ImportError("PyTorch is required to load the Attention-CNN model") from exc
        from resources.breathing.breathing_attention_cnn import (
            ATTENTION_PIPELINE_ID,
            BreathingAttentionCNN,
        )

        model_path = self.model_dir / "breathing_attention_cnn.pt"
        metadata_path = self.model_dir / "breathing_attention_cnn_meta.json"
        if not model_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing breathing-model artifacts: {model_path}, {metadata_path}"
            )

        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if self.metadata.get("pipeline_version") != ATTENTION_PIPELINE_ID:
            raise RuntimeError("Breathing metadata does not match the Attention-CNN ROI pipeline.")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model = BreathingAttentionCNN().to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        metadata_input = self.metadata["input"]
        self.input_shape = (
            int(metadata_input["channels"]),
            int(metadata_input["window_size"]),
            int(metadata_input["roi_bins"]),
        )
        return self

    def predict(self, input) -> dict[str, float]:
        """Return the Attention-CNN sigmoid probability for one ROI tensor."""
        if self.model is None or self.device is None or self.input_shape is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        import torch

        tensor = np.asarray(input, dtype=np.float32)
        if tensor.ndim == 3:
            tensor = tensor[None, ...]
        if tensor.ndim != 4 or tensor.shape[0] != 1:
            raise ValueError("Breathing input must have shape [2, 64, 7] or [1, 2, 64, 7].")
        if tuple(tensor.shape[1:]) != self.input_shape:
            raise ValueError(
                f"Breathing input must have shape [1, {self.input_shape[0]}, "
                f"{self.input_shape[1]}, {self.input_shape[2]}], got {tuple(tensor.shape)}."
            )

        with torch.no_grad():
            batch = torch.from_numpy(tensor).to(self.device)
            probability = float(torch.sigmoid(self.model(batch)).item())
        return {"breathing_probability": probability}
