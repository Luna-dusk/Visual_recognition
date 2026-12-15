"""Mode-switching runtime using the two original validated radar profiles."""

from __future__ import annotations

import collections
from datetime import datetime
import threading
import time
import os
import sys
from pathlib import Path

import main as legacy

from app.inference_manager import InferenceManager
from app.logger import DetectionLogger
from app.analytics import DataAnalytics, WeComNotifier
from app.websocket_server import RealtimeWebServer
from app.motion_pipeline import MotionRealtimePipeline
from app.occupancy_map import SpaceMapper, SpaceMapConfig
from app.rescue_planner import RescuePlanner
from app.rescue_briefing import BriefingService, BriefingUnavailable, describe_obstacles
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
    parser.add_argument("--motion-model-dir", type=Path, default=None,
                        help="Motion artifact directory; new metadata enables shared preprocessing")
    parser.add_argument("--motion-backend", choices=["tensorflow", "torch"], default="tensorflow")
    parser.add_argument("--rescue-entry", default="0.0,0.5",
                        help="Rescue entry point in radar-frame metres 'x,y' (default: 0.0,0.5)")
    parser.set_defaults(gui=True)
    args = parser.parse_args()

    def _parse_entry(text: str) -> tuple[float, float]:
        try:
            x_text, y_text = text.split(",", 1)
            return float(x_text), float(y_text)
        except ValueError:
            print(f"Invalid --rescue-entry {text!r}; using 0.0,0.5")
            return 0.0, 0.5

    rescue_entry = _parse_entry(args.rescue_entry)

    if args.motion_backend == "torch":
        os.environ["KERAS_BACKEND"] = "torch"
        # No TensorFlow is used on this path; avoid optional discovery of a
        # conflicting installation when Keras seeds or deserializes objects.
        sys.modules["tensorflow"] = None

    from app.motion_detector import MotionDetector
    manager = InferenceManager(motion_detector=MotionDetector(args.motion_model_dir))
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
    # Environment model: accumulate static echoes into the room layout while
    # both detection modes run.  Publishing is throttled; ingest is per frame.
    space_mapper = SpaceMapper(SpaceMapConfig())
    last_map_publish = 0.0
    smoothing = collections.deque(maxlen=3)
    radar = ProfileRadar(args.cli_port, args.data_port, args.motion_config)
    pump = None
    dashboard_bridge = dashboard_thread = None
    alarm_locked = False
    # Rescue routing: the last moving-person position is the fall goal; the
    # entry point defaults to --rescue-entry and can be re-picked by clicking
    # the GUI map.  A route is planned once a fall is confirmed.
    last_person_position: tuple[float, float] | None = None
    last_route_goal: tuple[float, float] | None = None
    briefing_service = BriefingService()
    briefing_thread: threading.Thread | None = None
    if args.gui:
        from gui.main_window import DashboardBridge, GuiThread
        dashboard_bridge = DashboardBridge()
        dashboard_thread = GuiThread(dashboard_bridge)
        dashboard_thread.start()
    if not briefing_service.configured():
        print("DeepSeek 简报：未配置 API Key（DEEPSEEK_API_KEY 或 .deepseek_key），仅显示 A* 路线。")

    def publish_briefing(text: str) -> None:
        if dashboard_bridge is not None:
            dashboard_bridge.publish_rescue_briefing(text)
        if web_server is not None:
            web_server.publish({"kind": "rescue_briefing", "text": text})

    def request_briefing(route: dict, obstacle_lines: list[str]) -> None:
        """Ask DeepSeek for the written briefing without blocking detection."""
        nonlocal briefing_thread
        if not route.get("reachable"):
            publish_briefing("入口到目标无可行路线：请检查环境地图或重新设置入口。")
            return
        if not briefing_service.configured():
            publish_briefing("已规划 A* 最优路线；未配置 DeepSeek API Key，大模型简报不可用。")
            return
        if briefing_thread is not None and briefing_thread.is_alive():
            return

        def worker() -> None:
            try:
                text = briefing_service.request(route, obstacle_lines)
            except BriefingUnavailable as exc:
                text = str(exc)
            except Exception as exc:  # Never let the briefing kill the runtime.
                text = f"大模型简报失败：{exc}"
            publish_briefing(text)

        briefing_thread = threading.Thread(target=worker, name="rescue-briefing", daemon=True)
        briefing_thread.start()

    def publish_rescue_route(goal: tuple[float, float]) -> None:
        """Plan an optimal route to ``goal`` and push it to every display."""
        nonlocal last_route_goal
        snapshot = space_mapper.snapshot()
        planner = RescuePlanner(
            snapshot.width_cells, snapshot.height_cells,
            snapshot.cell_size_m, snapshot.max_range_m,
        )
        route = planner.plan(snapshot.occupancy, rescue_entry, goal).to_dict()
        last_route_goal = goal
        if dashboard_bridge is not None:
            dashboard_bridge.publish_rescue_route(route)
        if web_server is not None:
            web_server.publish({"kind": "rescue_route", "route": route})
        obstacle_lines = describe_obstacles(
            snapshot.occupancy, snapshot.width_cells, snapshot.height_cells,
            snapshot.cell_size_m, snapshot.max_range_m,
        )
        request_briefing(route, obstacle_lines)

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
                        if web_server is not None:
                            web_server.publish({"kind": "alarm_reset", "mode": "motion"})
                    elif command == "plan_rescue_route":
                        if last_person_position is None:
                            publish_briefing("尚无人员位置记录：请让人在雷达前活动后再规划路线。")
                        else:
                            publish_rescue_route(last_person_position)
                    elif command.startswith("set_rescue_entry:"):
                        try:
                            entry_x, entry_y = command.split(":", 1)[1].split(",", 1)
                            rescue_entry = (float(entry_x), float(entry_y))
                        except ValueError:
                            continue
                        if last_route_goal is not None:
                            publish_rescue_route(last_route_goal)

            # Mirror the original alarm behaviour: confirmation locks inference
            # until the operator explicitly presses the GUI resume button.
            if alarm_locked:
                pump.get_pending(timeout=0.05)
                continue
            # A short wait lets the motion pipeline keep the original 50-ms
            # detection tick even between two 15-Hz radar frames.
            frames = pump.get_pending(timeout=0.01)
            for frame in frames:
                space_mapper.ingest(frame["points"], frame["timestamp"])
                moving = [p for p in frame["points"]
                          if abs(p.get("velocity", 0.0)) > space_mapper.config.static_velocity_threshold]
                if len(moving) >= 2:
                    last_person_position = (
                        sum(p["x"] for p in moving) / len(moving),
                        sum(p["y"] for p in moving) / len(moving),
                    )
            if web_server is not None or dashboard_bridge is not None:
                now_monotonic = time.monotonic()
                if now_monotonic - last_map_publish >= 1.0:
                    last_map_publish = now_monotonic
                    map_snapshot = space_mapper.snapshot().to_dict()
                    if dashboard_bridge is not None:
                        dashboard_bridge.publish_space_map(map_snapshot)
                    if web_server is not None:
                        web_server.publish({"kind": "space_map", **map_snapshot})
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
                         "activity": frame_features["motion_strength"], "probabilities": parsed.get("probabilities", {}),
                         "paused": bool(confirmation["confirmed"])}
                if web_server is not None:
                    web_server.publish(event)
                if dashboard_bridge is not None:
                    dashboard_bridge.publish("motion", raw_result, parsed, frame_features["distance_mean"])
                transition = controller.update_motion(
                    raw_result,
                    confirmation["still_candidate"],
                    frame_features["evidence_timestamp"],
                    confirmation["confirmed"],
                )["transition"]
                if confirmation["confirmed"]:
                    alarm_locked = True
                    notifier.notify_fall(event)
                    # Confirmed fall: plan the rescuer's route from the entry
                    # point to the fallen person (last moving position; fall
                    # back to the boresight distance if no point history).
                    goal = last_person_position or (0.0, float(frame_features["distance_mean"]))
                    publish_rescue_route(goal)
                if transition == "entered_breathing_mode":
                    if web_server is not None:
                        web_server.publish({"kind": "mode_change", "mode": "breathing",
                                            "status_text": "正在采集呼吸数据，等待新的判定。"})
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
                    if web_server is not None:
                        web_server.publish({"kind": "mode_change", "mode": "motion",
                                            "status_text": "正在恢复运动检测，等待新的判定。"})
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
