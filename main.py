"""Command-line runtime for motion-mode and breathing-mode detection.

Run from the ``project`` directory.  The default ports intentionally mirror
the existing breathing real-time application: CLI ``COM3`` and Data ``COM4``.
They can still be overridden when the radar enumerates different ports:

    python main.py --cli-port COM5 --data-port COM6

The configured radar firmware must emit both detected-point (TLV 1/9) and
Range Profile (TLV 2) data.  No GUI is created by this program.
"""

from __future__ import annotations

import argparse
import collections
import math
import queue
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.state_machine import DetectionMode, DetectionStateMachine
from app.result_parser import ResultParser
from app.inference_manager import InferenceManager
from app.logger import DetectionLogger


PROJECT_DIR = Path(__file__).resolve().parent
RESOURCES_DIR = PROJECT_DIR / "resources"
MAGIC_WORD = bytes((0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07))
CLI_BAUDRATE = 115200
DATA_BAUDRATE = 921600
NUM_RANGE_BINS = 128
MOTION_WINDOW_SECONDS = 1.0
MOTION_WINDOW_STEP_SECONDS = 0.1
MOTION_SEQUENCE_LENGTH = 25
BREATHING_WINDOW_SIZE = 64
BREATHING_STEP_SIZE = 16
BREATHING_STARTUP_FRAMES = 5


def configure_source_imports() -> None:
    """Compatibility hook retained for the standalone deployment layout."""


def extract_motion_frame(points: list[dict[str, float]], timestamp: float) -> dict[str, float]:
    """Build the original TCN-LSTM per-frame point-cloud features."""
    if not points:
        return {
            "motion_score": 0.0, "velocity_mean": 0.0, "velocity_p90": 0.0,
            "num_points": 0, "y_mean": 0.0, "y_range": 0.0,
            "distance_mean": 0.0, "x_mean": 0.0, "timestamp": timestamp,
        }
    velocities = [abs(point["velocity"]) for point in points]
    y_values = [point["y"] for point in points]
    distances = [math.hypot(point["x"], point["y"]) for point in points]
    p90_index = max(0, math.ceil(0.90 * len(velocities)) - 1)
    return {
        "motion_score": float(sum(velocities)),
        "velocity_mean": float(sum(velocities) / len(velocities)),
        "velocity_p90": float(sorted(velocities)[p90_index]),
        "num_points": len(points),
        "y_mean": float(sum(y_values) / len(y_values)),
        "y_range": float(max(y_values) - min(y_values)),
        "distance_mean": float(sum(distances) / len(distances)),
        "x_mean": float(sum(point["x"] for point in points) / len(points)),
        "timestamp": timestamp,
    }


class MotionInputBuilder:
    """Turn live point clouds into the raw [25, F] TCN-LSTM input sequence."""

    def __init__(self) -> None:
        from resources.motion.feature_utils import (
            extract_window_features,
            get_all_feature_names,
            is_plausible_frame,
        )

        self.extract_window_features = extract_window_features
        self.feature_names = tuple(get_all_feature_names())
        self.is_plausible_frame = is_plausible_frame
        self.frames: collections.deque[dict[str, float]] = collections.deque()
        self.window_history: collections.deque[dict[str, float]] = collections.deque(
            maxlen=MOTION_SEQUENCE_LENGTH
        )
        self.last_window_time: float | None = None

    def update(self, points: list[dict[str, float]], timestamp: float) -> np.ndarray | None:
        frame = extract_motion_frame(points, timestamp)
        if self.is_plausible_frame(frame):
            self.frames.append(frame)
        cutoff = timestamp - (MOTION_WINDOW_SECONDS * 2.0)
        while self.frames and self.frames[0]["timestamp"] < cutoff:
            self.frames.popleft()

        if self.last_window_time is not None and timestamp - self.last_window_time < MOTION_WINDOW_STEP_SECONDS:
            return None
        self.last_window_time = timestamp
        window = [frame for frame in self.frames if frame["timestamp"] >= timestamp - MOTION_WINDOW_SECONDS]
        if len(window) < 3:
            return None
        self.window_history.append(self.extract_window_features(window))
        if len(self.window_history) < MOTION_SEQUENCE_LENGTH:
            return None
        return np.asarray(
            [[features[name] for name in self.feature_names] for features in self.window_history],
            dtype=np.float32,
        )

    def reset_sequence(self) -> None:
        self.window_history.clear()
        self.last_window_time = None


class BreathingInputBuilder:
    """Turn live Range Profiles into the original [2, 64, 7] ROI tensor."""

    def __init__(self) -> None:
        from resources.breathing.breathing_attention_cnn import build_roi_amplitude_tensor
        from resources.breathing.breathing_feature_utils import (
            _local_roi_background_components,
            detect_dynamic_range_target,
            process_breathing_waveform,
        )

        self.build_roi_amplitude_tensor = build_roi_amplitude_tensor
        self.detect_dynamic_range_target = detect_dynamic_range_target
        self.local_roi_components = _local_roi_background_components
        self.process_breathing_waveform = process_breathing_waveform
        self.profiles: collections.deque[np.ndarray] = collections.deque(maxlen=BREATHING_WINDOW_SIZE)
        self.startup_remaining = BREATHING_STARTUP_FRAMES
        self.frames_since_prediction = 0
        self.has_predicted = False
        self.previous_target_bin: int | None = None
        self.last_target_info: dict | None = None
        self._trend_baseline: collections.deque[float] = collections.deque(maxlen=120)
        self.trend_value = 0.0
        self._display_raw_wave: collections.deque[float] = collections.deque(maxlen=BREATHING_WINDOW_SIZE)
        self.display_waveform: list[float] = []

    def update(self, range_profile: np.ndarray | None) -> np.ndarray | None:
        if range_profile is None:
            return None
        profile = np.asarray(range_profile, dtype=np.float32).reshape(-1)
        if profile.size < NUM_RANGE_BINS:
            profile = np.pad(profile, (0, NUM_RANGE_BINS - profile.size))
        self._update_trend(profile[:NUM_RANGE_BINS])
        if self.startup_remaining > 0:
            self.startup_remaining -= 1
            return None
        self.profiles.append(profile[:NUM_RANGE_BINS].copy())
        if len(self.profiles) < BREATHING_WINDOW_SIZE:
            return None
        if self.has_predicted:
            self.frames_since_prediction += 1
            if self.frames_since_prediction < BREATHING_STEP_SIZE:
                return None
        self.has_predicted = True
        self.frames_since_prediction = 0
        profiles = np.stack(self.profiles, axis=0)
        target = self.detect_dynamic_range_target(
            profiles,
            initial_bin=self.previous_target_bin,
            search_radius=2,
            expected_range=(0.5, 4.0),
        )
        self.last_target_info = target
        target_bin = int(target.get("target_range_bin", -1))
        if target_bin >= 0:
            self.previous_target_bin = target_bin
        return self.build_roi_amplitude_tensor(profiles, target["roi_track"])

    def reset(self) -> None:
        self.profiles.clear()
        self.startup_remaining = BREATHING_STARTUP_FRAMES
        self.frames_since_prediction = 0
        self.has_predicted = False
        self.previous_target_bin = None
        self.last_target_info = None
        self._trend_baseline.clear()
        self.trend_value = 0.0
        self._display_raw_wave.clear()
        self.display_waveform = []

    def _update_trend(self, profile: np.ndarray) -> None:
        """Build a display-only 5-Hz local-amplitude trend; never model input."""
        if self.previous_target_bin is None:
            start = int(0.5 / 4.0 * (NUM_RANGE_BINS - 1))
            end = int(4.0 / 4.0 * (NUM_RANGE_BINS - 1)) + 1
            level = float(np.median(profile[start:end])) if end > start else 0.0
        else:
            lo = max(0, self.previous_target_bin - 3)
            hi = min(profile.size, self.previous_target_bin + 4)
            level = float(np.mean(profile[lo:hi])) if hi > lo else 0.0
            centre, background = self.local_roi_components(profile, self.previous_target_bin, roi_radius=3)
            self._display_raw_wave.append(float(centre - background))
            if len(self._display_raw_wave) >= 8:
                wave = self.process_breathing_waveform(
                    np.asarray(self._display_raw_wave, dtype=np.float32), sample_rate=5.0
                )
                self.display_waveform = [float(value) for value in wave]
        baseline = float(np.median(self._trend_baseline)) if self._trend_baseline else level
        self._trend_baseline.append(level)
        relative_change = abs(level - baseline) / max(abs(baseline), 1e-6)
        self.trend_value = float(np.clip((relative_change * 80.0) / (1.0 + relative_change * 80.0), 0.0, 1.0))

    def progress_snapshot(self) -> dict[str, int]:
        """Expose live collection progress without changing model input."""
        return {
            "startup_remaining": int(self.startup_remaining),
            "collected_frames": len(self.profiles),
            "required_frames": BREATHING_WINDOW_SIZE,
        }


class RadarSession:
    """Minimal CLI/Data-UART reader for point cloud and Range Profile TLVs."""

    def __init__(self, cli_port: str, data_port: str, config_path: Path) -> None:
        configure_source_imports()
        import serial

        self.serial = serial
        self.cli_port = cli_port
        self.data_port = data_port
        self.config_path = config_path
        self.cli = None
        self.data = None
        self.buffer = b""

    def start(self) -> None:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Radar configuration not found: {self.config_path}")
        self.cli = self.serial.Serial(self.cli_port, CLI_BAUDRATE, timeout=0.5)
        self.data = self.serial.Serial(self.data_port, DATA_BAUDRATE, timeout=0.1)
        with self.config_path.open("r", encoding="utf-8") as config:
            for line in config:
                command = line.strip()
                if not command or command.startswith("%") or command == "sensorStart":
                    continue
                self.cli.write((command + "\n").encode())
                self.cli.readline()
                time.sleep(0.02)
        self.cli.write(b"sensorStart\n")
        time.sleep(1.0)

    def read_frames(self) -> list[dict[str, Any]]:
        if self.data is None:
            raise RuntimeError("Radar session has not started")
        if self.data.in_waiting:
            self.buffer += self.data.read(self.data.in_waiting)
        frames, self.buffer = self._parse_buffer(self.buffer)
        return frames

    @staticmethod
    def _parse_buffer(buffer: bytes) -> tuple[list[dict[str, Any]], bytes]:
        frames: list[dict[str, Any]] = []
        position = 0
        while position < len(buffer) - len(MAGIC_WORD):
            start = buffer.find(MAGIC_WORD, position)
            if start < 0:
                return frames, buffer[-(len(MAGIC_WORD) - 1):]
            if start + 40 > len(buffer):
                return frames, buffer[start:]
            total_length = struct.unpack_from("<I", buffer, start + 12)[0]
            if total_length < 40 or total_length > 131072:
                position = start + 1
                continue
            end = start + total_length
            if end > len(buffer):
                return frames, buffer[start:]
            number_tlvs = struct.unpack_from("<I", buffer, start + 32)[0]
            points, profile = RadarSession._parse_tlvs(buffer, start + 40, end, number_tlvs)
            frames.append({"timestamp": time.monotonic(), "points": points, "range_profile": profile})
            position = end
        return frames, buffer[position:]

    @staticmethod
    def _parse_tlvs(buffer: bytes, offset: int, frame_end: int, count: int) -> tuple[list[dict[str, float]], np.ndarray | None]:
        points: list[dict[str, float]] = []
        range_profile = None
        for _ in range(count):
            if offset + 8 > frame_end:
                break
            tlv_type, tlv_length = struct.unpack_from("<II", buffer, offset)
            data_start = offset + 8
            data_length = min(tlv_length, frame_end - data_start)
            if data_length < 0:
                break
            # The original fall project accepts *only* TLV type 1 as detected
            # points.  Type 9 has a different SDK meaning/layout on some
            # firmwares; decoding it as four floats contaminates the TCN-LSTM
            # input and can produce false sit/fall classifications with no
            # person present.
            if tlv_type == 1 and tlv_length >= 16:
                point_count = tlv_length // 16
                for index in range(point_count):
                    point_offset = data_start + index * 16
                    if point_offset + 16 > len(buffer):
                        break
                    x, y, z, velocity = struct.unpack_from("<4f", buffer, point_offset)
                    points.append({"x": x, "y": y, "z": z, "velocity": velocity})
            elif tlv_type == 2:
                bins = min(data_length // 2, NUM_RANGE_BINS)
                range_profile = np.frombuffer(buffer, dtype=np.uint16, count=bins, offset=data_start).astype(np.float32) / 10.0
                if bins < NUM_RANGE_BINS:
                    range_profile = np.pad(range_profile, (0, NUM_RANGE_BINS - bins))
            offset = data_start + data_length
        return points, range_profile

    def close(self) -> None:
        for port in (self.cli, self.data):
            if port is not None:
                try:
                    port.write(b"sensorStop\n") if port is self.cli else None
                    port.close()
                except (OSError, self.serial.SerialException):
                    pass


class RadarFramePump:
    """Continuously drain UART data while inference works on another thread.

    The queue is deliberately bounded.  When inference is slower than the
    sensor, the worker keeps recent frames and discards only stale history;
    this prevents an ever-growing latency between the displayed result and
    the person currently in front of the radar.
    """

    def __init__(self, radar: RadarSession, max_frames: int = 256) -> None:
        self.radar = radar
        self.frames: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_frames)
        self.stop_event = threading.Event()
        self.error: Exception | None = None
        self.dropped_frames = 0
        self._thread = threading.Thread(
            target=self._run,
            name="radar-uart-reader",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self._thread.join(timeout=1.0)

    def get_pending(self, timeout: float = 0.1) -> list[dict[str, Any]]:
        """Return all currently pending frames as one current-time batch."""
        try:
            result = [self.frames.get(timeout=timeout)]
        except queue.Empty:
            return []
        while True:
            try:
                result.append(self.frames.get_nowait())
            except queue.Empty:
                return result

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set():
                batch = self.radar.read_frames()
                if not batch:
                    time.sleep(0.002)
                    continue
                for frame in batch:
                    try:
                        self.frames.put_nowait(frame)
                    except queue.Full:
                        try:
                            self.frames.get_nowait()
                            self.dropped_frames += 1
                        except queue.Empty:
                            pass
                        self.frames.put_nowait(frame)
        except Exception as exc:  # Forward serial failures to the main loop.
            self.error = exc


def display_result(mode: str, raw_result: dict[str, float], parsed_result: dict[str, Any]) -> None:
    if mode == "motion":
        label = max(("walk", "sit", "fall"), key=lambda key: raw_result[key])
        chinese = {"walk": "行走", "sit": "坐下", "fall": "跌倒"}[label]
        print(f"\n当前模式: 运动检测\nTCN-LSTM: {chinese} {raw_result[label] * 100:.0f}%")
    else:
        print(f"\n当前模式: 呼吸检测\nAttention-CNN: 呼吸概率 {raw_result['breathing_probability'] * 100:.0f}%")
    chinese_status = {
        "ACTIVE_PERSON": "活动人员",
        "FALL_PERSON": "跌倒人员",
        "STATIC_PERSON": "静止生命人员",
        "DANGER_PERSON": "危险人员",
        "NO_PERSON": "未检测到人员",
    }[parsed_result["status"]]
    print(f"最终状态: {chinese_status}")


def main() -> None:
    parser = argparse.ArgumentParser(description="IWR1843 motion/breathing command-line runtime")
    # Match the original breathing real-time UI defaults so PyCharm can start
    # this unified runtime without mandatory command-line parameters.
    parser.add_argument("--cli-port", default="COM3", help="Radar CLI port (default: COM3)")
    parser.add_argument("--data-port", default="COM4", help="Radar data port (default: COM4)")
    parser.add_argument(
        "--config",
        type=Path,
        default=RESOURCES_DIR / "configs" / "profile_breathing.cfg",
        help="A verified config that enables both point cloud and Range Profile TLVs",
    )
    # The unified application is an upper-computer program, so clicking Run
    # starts its dashboard by default.  Keep a console-only option for serial
    # and model diagnostics.
    parser.add_argument(
        "--no-gui",
        dest="gui",
        action="store_false",
        help="Run without the PyQt5 dashboard (diagnostic use only)",
    )
    parser.set_defaults(gui=True)
    args = parser.parse_args()

    if not args.gui:
        print("正在加载 TCN-LSTM 与 Attention-CNN 模型...")
    manager = InferenceManager()
    manager.load_models()
    controller = DetectionStateMachine()
    result_parser = ResultParser()
    detection_logger = DetectionLogger()
    dashboard_bridge = None
    dashboard_thread = None
    if args.gui:
        from gui.main_window import DashboardBridge, GuiThread
        dashboard_bridge = DashboardBridge()
        dashboard_thread = GuiThread(dashboard_bridge)
        dashboard_thread.start()
    motion_builder = MotionInputBuilder()
    breathing_builder = BreathingInputBuilder()
    radar = RadarSession(args.cli_port, args.data_port, args.config)
    frame_pump = None

    try:
        if not args.gui:
            print(f"正在初始化雷达：CLI={args.cli_port}, DATA={args.data_port}")
        radar.start()
        frame_pump = RadarFramePump(radar)
        frame_pump.start()
        if not args.gui:
            print("系统已启动，当前模式：运动检测。按 Ctrl+C 退出。")
        while True:
            if frame_pump.error is not None:
                raise RuntimeError("Radar UART reader stopped") from frame_pump.error
            frames = frame_pump.get_pending()
            if not frames:
                continue
            mode = controller.mode.value
            model_input = None
            latest_frame = None
            # Preserve every UART frame in the feature window, but run at
            # most one model call for this batch.  This is the key latency
            # guard: a slow CPU never spends time classifying old windows.
            for queued_frame in frames:
                candidate = (
                    motion_builder.update(
                        queued_frame["points"], queued_frame["timestamp"]
                    )
                    if mode == DetectionMode.MOTION.value
                    else breathing_builder.update(queued_frame["range_profile"])
                )
                if candidate is not None:
                    model_input = candidate
                    latest_frame = queued_frame
            if model_input is None or latest_frame is None:
                continue

            raw_result = manager.predict(mode, model_input)
            parsed_result = result_parser.parse(mode, raw_result)
            if not args.gui:
                display_result(mode, raw_result, parsed_result)

            if mode == DetectionMode.MOTION.value:
                detection_logger.log_detection(
                    mode, motion_result=raw_result, final_result=parsed_result
                )
                if dashboard_bridge is not None:
                    distance = extract_motion_frame(
                        latest_frame["points"], latest_frame["timestamp"]
                    )["distance_mean"]
                    dashboard_bridge.publish(mode, raw_result, parsed_result, distance)
                status = controller.update_motion(raw_result, latest_frame["timestamp"])
                if status["transition"] == "entered_breathing_mode":
                    motion_builder.reset_sequence()
                    breathing_builder.reset()
            else:
                detection_logger.log_detection(
                    mode, breathing_result=raw_result, final_result=parsed_result
                )
                if dashboard_bridge is not None:
                    target_bin = breathing_builder.previous_target_bin
                    distance = (
                        None
                        if target_bin is None
                        else target_bin / (NUM_RANGE_BINS - 1) * 4.0
                    )
                    dashboard_bridge.publish(mode, raw_result, parsed_result, distance)
                status = controller.update_breathing(raw_result, latest_frame["timestamp"])
                if status["transition"] == "breathing_completed":
                    motion_builder.reset_sequence()
            continue
            for frame in frames:
                mode = controller.mode.value
                if mode == DetectionMode.MOTION.value:
                    model_input = motion_builder.update(frame["points"], frame["timestamp"])
                    if model_input is None:
                        continue
                    raw_result = manager.predict(mode, model_input)
                    parsed_result = result_parser.parse(mode, raw_result)
                    if not args.gui:
                        display_result(mode, raw_result, parsed_result)
                    detection_logger.log_detection(
                        mode, motion_result=raw_result, final_result=parsed_result
                    )
                    if dashboard_bridge is not None:
                        distance = extract_motion_frame(frame["points"], frame["timestamp"])["distance_mean"]
                        dashboard_bridge.publish(mode, raw_result, parsed_result, distance)
                    status = controller.update_motion(raw_result, frame["timestamp"])
                    if status["transition"] == "entered_breathing_mode":
                        motion_builder.reset_sequence()
                        breathing_builder.reset()
                        print("连续静止 30 秒，切换至呼吸检测模式。")
                else:
                    model_input = breathing_builder.update(frame["range_profile"])
                    if model_input is None:
                        continue
                    raw_result = manager.predict(mode, model_input)
                    parsed_result = result_parser.parse(mode, raw_result)
                    if not args.gui:
                        display_result(mode, raw_result, parsed_result)
                    detection_logger.log_detection(
                        mode, breathing_result=raw_result, final_result=parsed_result
                    )
                    if dashboard_bridge is not None:
                        target_bin = breathing_builder.previous_target_bin
                        distance = None if target_bin is None else target_bin / (NUM_RANGE_BINS - 1) * 4.0
                        dashboard_bridge.publish(mode, raw_result, parsed_result, distance)
                    status = controller.update_breathing(raw_result, frame["timestamp"])
                    if status["transition"] == "breathing_completed":
                        motion_builder.reset_sequence()
                        print("呼吸检测完成，返回运动检测模式。")
    except KeyboardInterrupt:
        if not args.gui:
            print("\n正在停止系统...")
    finally:
        if frame_pump is not None:
            frame_pump.stop()
        radar.close()
        detection_logger.close()
        if dashboard_thread is not None:
            dashboard_thread.stop()
            dashboard_thread.join(timeout=2.0)


if __name__ == "__main__":
    from app.runtime import main as runtime_main

    runtime_main()
