"""Repeatable, algorithm-neutral performance measurements for both models."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.state_machine import DetectionStateMachine
from app.inference_manager import InferenceManager


class PerformanceTester:
    """Measure model inference and controller-transition time in milliseconds."""

    def __init__(self, manager: InferenceManager, iterations: int = 20) -> None:
        if iterations < 1:
            raise ValueError("iterations must be at least one")
        self.manager = manager
        self.iterations = int(iterations)

    def run(self, motion_input: np.ndarray, breathing_input: np.ndarray) -> dict[str, float]:
        """Benchmark prebuilt inputs without changing either inference algorithm."""
        motion_ms = self._measure(lambda: self.manager.predict("motion", motion_input))
        breathing_ms = self._measure(lambda: self.manager.predict("breathing", breathing_input))
        switch_ms = self._measure_switch()
        return {
            "motion_inference_ms": motion_ms,
            "breathing_inference_ms": breathing_ms,
            "switch_time_ms": switch_ms,
            "total_latency_ms": motion_ms + breathing_ms + switch_ms,
        }

    def _measure(self, operation: Callable[[], object]) -> float:
        samples = []
        for _ in range(self.iterations):
            start = time.perf_counter()
            operation()
            samples.append((time.perf_counter() - start) * 1000.0)
        return float(statistics.mean(samples))

    def _measure_switch(self) -> float:
        samples = []
        for _ in range(self.iterations):
            controller = DetectionStateMachine()
            controller.update_motion({"normal": 1.0}, still_candidate=True, timestamp=0.0)
            start = time.perf_counter()
            controller.update_motion({"normal": 1.0}, still_candidate=True, timestamp=30.0)
            samples.append((time.perf_counter() - start) * 1000.0)
        return float(statistics.mean(samples))


def print_report(result: dict[str, float]) -> None:
    """Print the requested concise command-line performance report."""
    print(f"Motion inference: {result['motion_inference_ms']:.2f}ms")
    print(f"Breathing inference: {result['breathing_inference_ms']:.2f}ms")
    print(f"Switch time: {result['switch_time_ms']:.2f}ms")
    print(f"Total latency: {result['total_latency_ms']:.2f}ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark prebuilt motion and breathing model inputs")
    parser.add_argument("--motion-input", type=Path, required=True, help=".npy file shaped [25, F] or [1, 25, F]")
    parser.add_argument("--breathing-input", type=Path, required=True, help=".npy file shaped [2, 64, 7] or [1, 2, 64, 7]")
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    manager = InferenceManager()
    manager.load_models()
    tester = PerformanceTester(manager, iterations=args.iterations)
    result = tester.run(np.load(args.motion_input), np.load(args.breathing_input))
    print_report(result)


if __name__ == "__main__":
    main()
