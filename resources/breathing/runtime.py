"""Mode-switching runtime using the two original validated radar profiles."""

from __future__ import annotations

import collections
from datetime import datetime
import time
from pathlib import Path

import main as legacy

from app.inference_manager import InferenceManager
from app.logger import DetectionLogger
from app.analytics import DataAnalytics, WeComNotifier
from app.websocket_server import RealtimeWebServer
from app.motion_pipeline import MotionRealtimePipeline
from app.result_parser import ResultParser
from app.state_machine import DetectionStateMachine


class ProfileRadar(legacy.RadarSession):
    """Reuse the existing UART parser while allowing profile changes in place."""

    def apply_profile(self, config_path: Path) -> None:
        if self.cli is None or self.data is None:
            raise RuntimeError("Radar serial ports are not open")
        if not config_path.exists():
            raise FileNotFoundError(f"Radar configuration not found: {config_path}")
        self.cli.write(b"sensorStop\n")
        time.sleep(0.1)
        self.data.reset_input_buffer()
        self.buffer = b""
        for line in config_path.read_text(encoding="utf-8").splitlines():
            command = line.strip()
            if not command or command.startswith("%") or command in ("sensorStop", "sensorStart"):
                continue
            self.cli.write((command + "\n").encode())
            self.cli.readline()
            time.sleep(0.02)
        self.cli.write(b"sensorStart\n")
        self.cli.readline()
        self.config_path = config_path
        time.sleep(1.0)


def _switch_profile(radar: ProfileRadar, pump: legacy.RadarFramePump, config_path: Path) -> legacy.RadarFramePump:
    pump.stop()
    radar.apply_profile(config_path)
    replacement = legacy.RadarFramePump(radar)
    replacement.start()
    return replacement


def main() -> None:
    parser = legacy.argparse.ArgumentParser(description="IWR1843 dual-mode safety runtime")
    parser.add_argument("--cli-port", default="COM3")
    parser.add_argument("--data-port", default="COM4")
    parser.add_argument("--motion-config", type=Path, default=legacy.RESOURCES_DIR / "configs" / "profile_motion.cfg")
    parser.add_argument("--breathing-config", type=Path, default=legacy.RESOURCES_DIR / "configs" / "profile_breathing.cfg")
    parser.add_argument("--no-gui", dest="gui", action="store_false")
    parser.add_argument("--web-port", type=int, default=8765, help="WebSocket/mobile dashboard port; use 0 to disable")
    parser.add_argument("--wecom-webhook", default=None, help="WeCom group robot webhook; defaults to WECOM_WEBHOOK_URL")
    parser.set_defaults(gui=True)
    args = parser.parse_args()

    manager = InferenceManager()
    manager.load_models()
    # Motion TCN-LSTM has no separate "no person" label; its validated
    # normal/still candidate is therefore used for a 10-second handoff to
    # breathing confirmation.
    controller = DetectionStateMachine(
        stillness_seconds=10.0,
        breathing_absence_seconds=30.0,
        breathing_threshold=0.40,
    )
    result_parser = ResultParser(breathing_threshold=0.40)
    logger = DetectionLogger()
    analytics = DataAnalytics(logger.database_path)
    notifier = WeComNotifier(args.wecom_webhook)
    print("企业微信告警：已启用。" if notifier.enabled else "企业微信告警：未配置 Webhook。")
    web_server = RealtimeWebServer(port=args.web_port) if args.web_port else None
    if web_server is not None:
        web_server.start()
        print(f"Web dashboard: http://127.0.0.1:{args.web_port}")
    motion_pipeline = MotionRealtimePipeline(manager)
    breathing_builder = legacy.BreathingInputBuilder()
    smoothing = collections.deque(maxlen=3)
    radar = ProfileRadar(args.cli_port, args.data_port, args.motion_config)
    pump = None
    dashboard_bridge = dashboard_thread = None
    alarm_locked = False
    if args.gui:
        from gui.main_window import DashboardBridge, GuiThread
        dashboard_bridge = DashboardBridge()
        dashboard_thread = GuiThread(dashboard_bridge)
        dashboard_thread.start()

    try:
        radar.start()
        pump = legacy.RadarFramePump(radar)
        pump.start()
        while True:
            if pump.error is not None:
                raise RuntimeError("Radar UART reader stopped") from pump.error
            if dashboard_bridge is not None:
                for command in dashboard_bridge.get_commands():
                    if command == "resume_detection" and alarm_locked:
                        alarm_locked = False
                        controller.reset()
                        motion_pipeline.reset()
                        breathing_builder.reset()
                        smoothing.clear()
                        dashboard_bridge.publish_alarm_reset()

            # Mirror the original alarm behaviour: confirmation locks inference
            # until the operator explicitly presses the GUI resume button.
            if alarm_locked:
                pump.get_pending(timeout=0.05)
                continue
            # A short wait lets the motion pipeline keep the original 50-ms
            # detection tick even between two 15-Hz radar frames.
            frames = pump.get_pending(timeout=0.01)
            mode = controller.mode.value
            if mode == "motion":
                for frame in frames:
                    motion_pipeline.ingest(frame["points"], frame["timestamp"])
                completed = motion_pipeline.tick()
                if completed is None:
                    continue
                raw_result, confirmation, frame_features = completed
                parsed = result_parser.parse("motion", raw_result, confirmation)
                logger.log_detection(
                    "motion",
                    motion_result=raw_result,
                    final_result=parsed,
                    fall_confirmation=confirmation,
                    motion_features=frame_features,
                )
                event = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "mode": "motion",
                         "status": parsed["status"], "confidence": parsed["confidence"],
                         "activity": frame_features["motion_strength"], "probabilities": parsed.get("probabilities", {})}
                if web_server is not None:
                    web_server.publish(event)
                if dashboard_bridge is not None:
                    dashboard_bridge.publish("motion", raw_result, parsed, frame_features["distance_mean"])
                transition = controller.update_motion(
                    raw_result,
                    confirmation["still_candidate"],
                    time.monotonic(),
                    confirmation["confirmed"],
                )["transition"]
                if confirmation["confirmed"]:
                    alarm_locked = True
                    notifier.notify_fall(event)
                if transition == "entered_breathing_mode":
                    if dashboard_bridge is not None:
                        dashboard_bridge.publish_mode_change(
                            "breathing", "\u6b63\u5728\u5224\u65ad\u662f\u5426\u6709\u4eba\u5b58\u5728\u2026"
                        )
                    motion_pipeline.reset()
                    breathing_builder.reset()
                    smoothing.clear()
                    pump = _switch_profile(radar, pump, args.breathing_config)
            else:
                model_input = latest = None
                for frame in frames:
                    candidate = breathing_builder.update(frame["range_profile"])
                    if candidate is not None:
                        model_input, latest = candidate, frame
                    if dashboard_bridge is not None:
                        progress = breathing_builder.progress_snapshot()
                        dashboard_bridge.publish_breathing_progress(
                            progress["collected_frames"],
                            progress["required_frames"],
                            progress["startup_remaining"],
                            controller.no_breathing_elapsed(frame["timestamp"]),
                            breathing_builder.trend_value,
                            breathing_builder.display_waveform,
                        )
                if model_input is None or latest is None:
                    continue
                raw_result = manager.predict("breathing", model_input)
                raw_probability = raw_result["breathing_probability"]
                smoothing.append(raw_probability)
                raw_result["raw_breathing_probability"] = raw_probability
                raw_result["breathing_probability"] = float(legacy.np.median(smoothing))
                raw_result["smoothed_breathing_probability"] = raw_result["breathing_probability"]
                parsed = result_parser.parse("breathing", raw_result)
                logger.log_detection("breathing", breathing_result=raw_result, final_result=parsed)
                if web_server is not None:
                    web_server.publish({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "mode": "breathing",
                                        "status": parsed["status"], "confidence": parsed["confidence"], "activity": breathing_builder.trend_value,
                                        "breathing_probability": raw_result["breathing_probability"]})
                if dashboard_bridge is not None:
                    target = breathing_builder.previous_target_bin
                    distance = None if target is None else target / (legacy.NUM_RANGE_BINS - 1) * 4.0
                    dashboard_bridge.publish("breathing", raw_result, parsed, distance)
                transition = controller.update_breathing(raw_result, latest["timestamp"])["transition"]
                if dashboard_bridge is not None:
                    progress = breathing_builder.progress_snapshot()
                    dashboard_bridge.publish_breathing_progress(
                        progress["collected_frames"],
                        progress["required_frames"],
                        progress["startup_remaining"],
                        controller.no_breathing_elapsed(latest["timestamp"]),
                        breathing_builder.trend_value,
                        breathing_builder.display_waveform,
                    )
                if transition == "breathing_absent_timeout":
                    if dashboard_bridge is not None:
                        dashboard_bridge.publish_mode_change(
                            "motion", "\u8fde\u7eed 30 \u79d2\u672a\u68c0\u6d4b\u5230\u547c\u5438\uff0c\u6b63\u5728\u6062\u590d\u8fd0\u52a8\u68c0\u6d4b\u2026"
                        )
                    motion_pipeline.reset()
                    breathing_builder.reset()
                    smoothing.clear()
                    pump = _switch_profile(radar, pump, args.motion_config)
    finally:
        if pump is not None:
            pump.stop()
        radar.close()
        logger.close()
        report = analytics.write_daily_report(legacy.PROJECT_DIR / "results" / "daily_report.json")
        print(f"Daily report written: {report}")
        if web_server is not None:
            web_server.close()
        if dashboard_thread is not None:
            dashboard_thread.stop()
            dashboard_thread.join(timeout=2.0)
