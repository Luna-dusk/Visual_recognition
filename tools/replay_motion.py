"""Replay one CSV through the new motion preprocessing and inference wrapper."""
import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "results/motion_retrained_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "results/motion_replay.csv")
    args = parser.parse_args()
    os.environ["KERAS_BACKEND"] = "torch"
    sys.modules["tensorflow"] = None
    import torch
    torch.set_num_threads(4)
    from app.motion_detector import MotionDetector
    from resources.motion.preprocessing import MotionSequenceBuilder, PIPELINE_ID
    from tools.evaluate_motion import write_csv
    detector = MotionDetector(args.model_dir).load_model()
    if detector.metadata.get("pipeline_version") != PIPELINE_ID:
        parser.error("Replay requires the new model's preprocessing metadata")
    builder = MotionSequenceBuilder()
    output = []
    keys = ["timestamp", "x_mean", "y_mean", "y_range", "velocity_mean", "velocity_p90",
            "motion_score", "num_points", "distance_mean", "velocity_y_mean"]
    with args.recording.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            frame = {key: float(row[key]) for key in keys if row.get(key) not in ("", None)}
            for sample in builder.update(frame):
                result = detector.predict(sample["input"])
                label = max(("fall", "normal", "sit", "walk"), key=lambda key: result[key])
                output.append({"start": sample["start"], "end": sample["end"], "prediction": label, **result})
    if not output:
        parser.error("No complete valid sequence in this recording")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, output, list(output[0]))
    print(f"Replayed {len(output)} sequences; saved {args.output}")
    print("Classification only; no fall-event confirmation, breathing or live sensor test.")


if __name__ == "__main__":
    main()
