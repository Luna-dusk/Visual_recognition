"""Thread-isolated PyQt5 dashboard for live person-status display.

The inference loop must only call ``DashboardBridge.publish``.  Qt widgets are
created and updated exclusively in ``GuiThread`` so model inference never
waits for painting or user interaction.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from typing import Any

from PyQt5.QtCore import QPoint, QTimer, Qt
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygon
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class DashboardBridge:
    """Thread-safe one-way channel from the inference loop to the GUI."""

    def __init__(self) -> None:
        self._events: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=128)
        self._commands: queue.Queue[str] = queue.Queue(maxsize=8)

    def publish(
        self,
        mode: str,
        model_result: dict[str, float],
        parsed_result: dict[str, Any],
        distance_m: float | None = None,
    ) -> None:
        event = {
            "kind": "result",
            "produced_at": time.monotonic(),
            "mode": mode,
            "model_result": dict(model_result),
            "parsed_result": dict(parsed_result),
            "distance_m": distance_m,
        }
        try:
            self._events.put_nowait(event)
        except queue.Full:
            try:
                self._events.get_nowait()
            except queue.Empty:
                pass
            self._events.put_nowait(event)

    def close(self) -> None:
        try:
            self._events.put_nowait({"kind": "close"})
        except queue.Full:
            self.drain()
            self._events.put_nowait({"kind": "close"})

    def publish_alarm_reset(self) -> None:
        """Tell the Qt thread that the runtime has accepted a resume request."""
        try:
            self._events.put_nowait({"kind": "alarm_reset", "produced_at": time.monotonic()})
        except queue.Full:
            pass

    def publish_mode_change(self, mode: str, status_text: str) -> None:
        """Immediately update the dashboard when the radar profile switches."""
        try:
            self._events.put_nowait({"kind": "mode_change", "mode": mode, "status_text": status_text,
                                     "produced_at": time.monotonic()})
        except queue.Full:
            pass

    def publish_space_map(self, map_dict: dict[str, Any]) -> None:
        """Publish a throttled occupancy-grid snapshot for the scene panel."""
        try:
            self._events.put_nowait({"kind": "space_map", "map": map_dict,
                                     "produced_at": time.monotonic()})
        except queue.Full:
            pass

    def publish_rescue_route(self, route: dict[str, Any]) -> None:
        """Publish an A*-planned rescue route for map overlay."""
        try:
            self._events.put_nowait({"kind": "rescue_route", "route": route,
                                     "produced_at": time.monotonic()})
        except queue.Full:
            pass

    def publish_rescue_briefing(self, text: str) -> None:
        """Publish the DeepSeek rescue briefing text."""
        try:
            self._events.put_nowait({"kind": "rescue_briefing", "text": text,
                                     "produced_at": time.monotonic()})
        except queue.Full:
            pass

    def request_set_rescue_entry(self, x_m: float, y_m: float) -> None:
        """Ask the runtime to move the rescue entry point to map metres."""
        try:
            self._commands.put_nowait(f"set_rescue_entry:{x_m:.2f},{y_m:.2f}")
        except queue.Full:
            pass

    def request_plan_rescue_route(self) -> None:
        """Ask the runtime to plan a route to the last moving-person position."""
        try:
            self._commands.put_nowait("plan_rescue_route")
        except queue.Full:
            pass

    def publish_breathing_progress(
        self, collected_frames: int, required_frames: int, startup_remaining: int,
        no_breathing_seconds: float | None = None, trend_value: float | None = None,
        waveform: list[float] | None = None,
    ) -> None:
        try:
            self._events.put_nowait({
                "kind": "breathing_progress",
                "produced_at": time.monotonic(),
                "collected_frames": int(collected_frames),
                "required_frames": int(required_frames),
                "startup_remaining": int(startup_remaining),
                "no_breathing_seconds": no_breathing_seconds,
                "trend_value": trend_value,
                "waveform": waveform,
            })
        except queue.Full:
            pass

    def request_resume_detection(self) -> None:
        try:
            self._commands.put_nowait("resume_detection")
        except queue.Full:
            pass

    def get_commands(self) -> list[str]:
        commands: list[str] = []
        while True:
            try:
                commands.append(self._commands.get_nowait())
            except queue.Empty:
                return commands

    def drain(self) -> list[dict[str, Any]]:
        events = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return events


class RealtimeCurve(QWidget):
    """Minimal dependency-free curve of recent motion/breathing confidence."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.values: deque[float] = deque(maxlen=120)
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def append(self, value: float) -> None:
        self.values.append(max(0.0, min(1.0, float(value))))
        self.update()

    def set_waveform(self, waveform: list[float]) -> None:
        """Render a centred breathing waveform without treating it as probability."""
        raw = [float(value) for value in waveform]
        if not raw:
            return
        scale = max(max(abs(value) for value in raw), 1e-9)
        self.values = deque(
            [max(0.05, min(0.95, 0.5 + 0.45 * value / scale)) for value in raw],
            maxlen=120,
        )
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt callback name
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111827"))
        margin = 28
        area = self.rect().adjusted(margin, 12, -12, -margin)
        painter.setPen(QPen(QColor("#475569"), 1))
        for index in range(5):
            y = area.top() + int(area.height() * index / 4)
            painter.drawLine(area.left(), y, area.right(), y)
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(4, 18, "1.0")
        painter.drawText(4, area.bottom(), "0.0")
        if len(self.values) < 2:
            return
        painter.setPen(QPen(QColor("#38BDF8"), 2))
        values = list(self.values)
        for index in range(1, len(values)):
            x1 = area.left() + int(area.width() * (index - 1) / (len(values) - 1))
            x2 = area.left() + int(area.width() * index / (len(values) - 1))
            y1 = area.bottom() - int(area.height() * values[index - 1])
            y2 = area.bottom() - int(area.height() * values[index])
            painter.drawLine(x1, y1, x2, y2)


class SceneMapWidget(QWidget):
    """Top-down view of the accumulated environment model.

    Static structure is drawn as a heat overlay (walls/furniture), the live
    dynamic points as bright dots, and the radar itself as a marker at the
    bottom centre.  Depth gridlines and an on-canvas legend make the view
    self-explanatory: radar at the bottom, its forward direction pointing up.
    Pure presentation: it renders whatever snapshot arrives.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.map_dict: dict[str, Any] | None = None
        self.route: dict[str, Any] | None = None
        self.entry_callback: Any = None  # callable(x_m, y_m) set by MainWindow
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_map(self, map_dict: dict[str, Any]) -> None:
        self.map_dict = map_dict
        self.update()

    def set_route(self, route: dict[str, Any] | None) -> None:
        self.route = route
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt callback name
        """Click on the map to move the rescue entry point."""
        map_dict = self.map_dict
        if not map_dict or self.entry_callback is None:
            super().mousePressEvent(event)
            return
        area = self.rect().adjusted(36, 24, -12, -22)
        width = int(map_dict["width_cells"])
        height = int(map_dict["height_cells"])
        cell = float(map_dict["cell_size_m"])
        max_range = float(map_dict["max_range_m"])
        fx = (event.x() - area.left()) / max(area.width(), 1)
        fy = (event.y() - area.top()) / max(area.height(), 1)
        if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
            return
        x_m = fx * width * cell - max_range
        y_m = max_range - fy * height * cell
        self.entry_callback(round(x_m, 2), max(0.0, round(y_m, 2)))

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt callback name
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111827"))
        map_dict = self.map_dict
        if not map_dict:
            painter.setPen(QColor("#64748B"))
            painter.drawText(self.rect(), Qt.AlignCenter, "等待空间建模数据…")
            return
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        # Left margin holds the depth scale; the top strip holds the legend.
        area = self.rect().adjusted(36, 24, -12, -22)
        width = int(map_dict["width_cells"])
        height = int(map_dict["height_cells"])
        cell = float(map_dict["cell_size_m"])
        max_range = float(map_dict["max_range_m"])
        occupancy = map_dict.get("occupancy") or []
        cell_w = area.width() / width
        cell_h = area.height() / height

        def to_px(x_m: float, y_m: float) -> tuple[int, int]:
            """Radar frame (metres) -> widget pixels; y=0 at bottom."""
            return (int(area.left() + (x_m + max_range) / cell * cell_w),
                    int(area.top() + (max_range - y_m) / cell * cell_h))

        # Depth gridlines every metre, labelled on the left edge, so a blob's
        # distance from the radar can be read directly.
        painter.setPen(QPen(QColor("#1F2A3C"), 1, Qt.DashLine))
        for metres in range(1, int(max_range) + 1):
            _, py = to_px(0.0, metres)
            painter.drawLine(area.left(), py, area.right(), py)
            painter.setPen(QColor("#64748B"))
            painter.drawText(2, py + 4, f"{metres}m")
            painter.setPen(QPen(QColor("#1F2A3C"), 1, Qt.DashLine))
        # Radar boresight: the centre line straight ahead of the radar.
        cx, _ = to_px(0.0, 0.0)
        painter.drawLine(cx, area.top(), cx, area.bottom())

        # Static structure: walls/furniture accumulated over time.
        for row in range(height):
            base = row * width
            for col in range(width):
                value = occupancy[base + col] if base + col < len(occupancy) else 0.0
                if value < 0.2:
                    continue
                color = QColor("#38BDF8")
                color.setAlpha(int(255 * min(1.0, value)))
                painter.fillRect(
                    int(area.left() + col * cell_w),
                    int(area.top() + row * cell_h),
                    math.ceil(cell_w),
                    math.ceil(cell_h),
                    color,
                )

        # Live moving person points.
        for point in map_dict.get("dynamic_points") or []:
            px, py = to_px(float(point["x"]), float(point["y"]))
            painter.setBrush(QColor("#EF4444"))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(px - 4, py - 4, 8, 8)

        # A* rescue route: green polyline from entry to the fallen person.
        route = self.route
        if route:
            if route.get("reachable") and len(route.get("path") or []) >= 2:
                painter.setPen(QPen(QColor("#22C55E"), 2.5))
                painter.setBrush(Qt.NoBrush)
                painter.drawPolyline(QPolygon(
                    [QPoint(*to_px(float(px_m), float(py_m)))
                     for px_m, py_m in route["path"]]
                ))
            if route.get("start"):
                sx, sy = to_px(float(route["start"][0]), float(route["start"][1]))
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#22C55E"))
                painter.drawEllipse(sx - 5, sy - 5, 10, 10)
                painter.setPen(QColor("#86EFAC"))
                painter.drawText(sx + 8, sy - 6, "入口")
            if route.get("goal"):
                gx, gy = to_px(float(route["goal"][0]), float(route["goal"][1]))
                painter.setPen(QPen(QColor("#F87171"), 2))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(gx - 7, gy - 7, 14, 14)
                painter.setPen(QColor("#FCA5A5"))
                painter.drawText(gx + 9, gy - 8, "目标")
            if not route.get("reachable"):
                painter.setPen(QColor("#F87171"))
                painter.drawText(area, Qt.AlignCenter, "入口到目标无可行路线")

        # Radar position marker at y=0, x=0.
        painter.setBrush(QColor("#FACC15"))
        painter.drawEllipse(cx - 5, area.bottom() - 5, 10, 10)
        painter.setPen(QColor("#E2E8F0"))
        painter.drawText(cx + 9, area.bottom() + 4, "雷达")

        # Orientation hint: forward is up.
        painter.setPen(QColor("#64748B"))
        painter.drawText(area.right() - 60, area.top() - 8, "▲ 正前方")

        # Legend strip.
        legend_y = 12
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#38BDF8"))
        painter.drawRect(area.left(), legend_y - 7, 10, 10)
        painter.setBrush(QColor("#EF4444"))
        painter.drawEllipse(area.left() + 96, legend_y - 7, 10, 10)
        painter.setBrush(QColor("#FACC15"))
        painter.drawEllipse(area.left() + 196, legend_y - 7, 10, 10)
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(area.left() + 14, legend_y + 3, "墙体/家具")
        painter.drawText(area.left() + 110, legend_y + 3, "人(移动)")
        painter.drawText(area.left() + 210, legend_y + 3, "雷达")


class MainWindow(QMainWindow):
    """Presentation-only window; it never loads models or reads radar UART."""

    def __init__(self, bridge: DashboardBridge) -> None:
        super().__init__()
        self.bridge = bridge
        self._alarm_active = False
        self._alarm_on = False
        self._last_result_at: float | None = None
        self._data_expired = False
        self._alarm_timer = QTimer(self)
        self._alarm_timer.timeout.connect(self._toggle_alarm_flash)
        self.setWindowTitle("毫米波雷达人员生命状态检测系统")
        self.resize(960, 680)
        self._build_ui()
        self.scene_map.entry_callback = self._on_entry_selected
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._consume_events)
        self.timer.start(50)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(16)

        title = QLabel("IWR1843 室内人员生命状态检测")
        title.setStyleSheet("font-size: 24px; font-weight: 700; color: #E2E8F0;")
        layout.addWidget(title)
        title.setVisible(False)
        self.title_label = QLabel("IWR1843 \u5ba4\u5185\u4eba\u5458\u8fd0\u52a8\u72b6\u6001\u68c0\u6d4b\u7cfb\u7edf")
        self.title_label.setStyleSheet("font-size: 24px; font-weight: 700; color: #38BDF8;")
        layout.addWidget(self.title_label)

        cards = QHBoxLayout()
        self.mode_value = self._card(cards, "当前检测模式", "运动检测", "#38BDF8")
        self.state_value = self._card(cards, "当前人员状态", "等待雷达数据", "#F8FAFC", large=True)
        layout.addLayout(cards)

        self.freshness_label = QLabel("等待有效判定数据")
        self.freshness_label.setWordWrap(True)
        self.freshness_label.setStyleSheet("font-size: 13px; color: #FBBF24;")
        layout.addWidget(self.freshness_label)

        buttons = QHBoxLayout()
        self.rescue_button = QPushButton("规划搜救路线")
        self.rescue_button.clicked.connect(self._request_rescue_route)
        self.rescue_button.setStyleSheet(
            "QPushButton { background: #16A34A; color: white; border: 0; border-radius: 8px; "
            "font-size: 16px; font-weight: 700; padding: 10px 24px; } "
            "QPushButton:disabled { background: #334155; color: #94A3B8; }"
        )
        buttons.addWidget(self.rescue_button)
        buttons.addStretch(1)
        self.resume_button = QPushButton("恢复检测")
        self.resume_button.setEnabled(False)
        self.resume_button.clicked.connect(self._request_resume_detection)
        self.resume_button.setStyleSheet(
            "QPushButton { background: #2563EB; color: white; border: 0; border-radius: 8px; "
            "font-size: 16px; font-weight: 700; padding: 10px 24px; } "
            "QPushButton:disabled { background: #334155; color: #94A3B8; }"
        )
        buttons.addWidget(self.resume_button)
        layout.addLayout(buttons)

        self.result_frame = QFrame()
        self.result_frame.setStyleSheet("QFrame { background: #1E293B; border-radius: 12px; }")
        result_layout = QGridLayout(self.result_frame)
        result_layout.setContentsMargins(20, 16, 20, 16)
        self.walk_value = self._metric(result_layout, 0, "行走概率")
        self.sit_value = self._metric(result_layout, 1, "坐下概率")
        self.fall_value = self._metric(result_layout, 2, "跌倒概率")
        layout.addWidget(self.result_frame)

        self.breathing_progress_frame = QFrame()
        self.breathing_progress_frame.setStyleSheet(
            "QFrame { background: #1E293B; border-radius: 12px; }"
        )
        breathing_layout = QGridLayout(self.breathing_progress_frame)
        breathing_layout.setContentsMargins(20, 16, 20, 16)
        self.window_progress_value = self._metric(
            breathing_layout, 0, "\u6570\u636e\u7a97\u53e3\u91c7\u96c6"
        )
        self.absence_timer_value = self._metric(
            breathing_layout, 1, "\u65e0\u547c\u5438\u56de\u9000\u8ba1\u65f6"
        )
        self.roi_process_value = self._metric(
            breathing_layout, 2, "\u5f53\u524d\u6d41\u7a0b"
        )
        layout.addWidget(self.breathing_progress_frame)

        self.curve_title = QLabel("实时置信度曲线")
        self.curve_title.setStyleSheet("font-size: 16px; font-weight: 600; color: #E2E8F0;")
        layout.addWidget(self.curve_title)
        self.curve = RealtimeCurve()
        layout.addWidget(self.curve, stretch=1)

        self.map_title = QLabel("空间建模 · 俯视场景地图（雷达在底部黄点处，正前方朝上）")
        self.map_title.setStyleSheet("font-size: 16px; font-weight: 600; color: #E2E8F0;")
        layout.addWidget(self.map_title)
        self.scene_map = SceneMapWidget()
        layout.addWidget(self.scene_map, stretch=1)
        self.map_route_label = QLabel("点击地图任意位置可设置搜救入口；确认跌倒后自动规划 A* 最优路线")
        self.map_route_label.setWordWrap(True)
        self.map_route_label.setStyleSheet("font-size: 13px; color: #94A3B8;")
        layout.addWidget(self.map_route_label)
        self.map_briefing_label = QLabel("")
        self.map_briefing_label.setWordWrap(True)
        self.map_briefing_label.setStyleSheet("font-size: 13px; color: #A5B4FC;")
        self.map_briefing_label.setVisible(False)
        layout.addWidget(self.map_briefing_label)
        root.setStyleSheet("background: #0F172A;")
        self.breathing_progress_frame.setVisible(False)

    def _card(self, layout: QHBoxLayout, title: str, value: str, color: str, large: bool = False) -> QLabel:
        frame = QFrame()
        frame.setStyleSheet("QFrame { background: #1E293B; border-radius: 12px; }")
        card_layout = QVBoxLayout(frame)
        label = QLabel(title)
        label.setStyleSheet("font-size: 14px; color: #94A3B8;")
        result = QLabel(value)
        size = 28 if large else 20
        result.setStyleSheet(f"font-size: {size}px; font-weight: 700; color: {color};")
        result.setWordWrap(True)
        card_layout.addWidget(label)
        card_layout.addWidget(result)
        layout.addWidget(frame, stretch=1)
        return result

    def _set_fall_alarm(self, active: bool) -> None:
        """Flash the complete dashboard only for a confirmed fall alarm."""
        if active and not self._alarm_active:
            self._alarm_active = True
            self._alarm_on = True
            self._alarm_timer.start(350)
            self._apply_alarm_background()
            self.resume_button.setEnabled(True)
        elif not active and self._alarm_active:
            self._alarm_active = False
            self._alarm_on = False
            self._alarm_timer.stop()
            self.centralWidget().setStyleSheet("background: #0F172A;")
            self.resume_button.setEnabled(False)

    def _request_resume_detection(self) -> None:
        self.resume_button.setEnabled(False)
        self.bridge.request_resume_detection()

    def _request_rescue_route(self) -> None:
        """Manual trigger: plan a route to the last seen moving person."""
        self.bridge.request_plan_rescue_route()
        self.map_route_label.setText("正在规划搜救路线…")
        self.map_route_label.setStyleSheet("font-size: 13px; color: #FBBF24;")

    def _toggle_alarm_flash(self) -> None:
        self._alarm_on = not self._alarm_on
        self._apply_alarm_background()

    def _apply_alarm_background(self) -> None:
        color = "#7F1D1D" if self._alarm_on else "#1F0505"
        self.centralWidget().setStyleSheet(f"background: {color};")

    @staticmethod
    def _metric(layout: QGridLayout, row: int, title: str) -> QLabel:
        label = QLabel(title)
        label.setStyleSheet("font-size: 15px; color: #CBD5E1;")
        value = QLabel("--")
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        value.setStyleSheet("font-size: 18px; font-weight: 600; color: #F8FAFC;")
        layout.addWidget(label, row, 0)
        layout.addWidget(value, row, 1)
        return value

    def _consume_events(self) -> None:
        events = self.bridge.drain()
        for event in events:
            if event["kind"] == "close":
                QApplication.quit()
                return
            if event["kind"] == "alarm_reset":
                self._set_fall_alarm(False)
                self._last_result_at = None
                self._data_expired = False
                self.freshness_label.setText("已恢复检测，等待新的有效判定")
                self._clear_current_metrics()
                self.state_value.setText("已恢复检测，正在建立运动序列")
                self.state_value.setStyleSheet("font-size: 28px; font-weight: 700; color: #F8FAFC;")
                continue
            if event["kind"] == "mode_change":
                self._apply_mode_change(event["mode"], event["status_text"])
                continue
            if event["kind"] == "breathing_progress":
                self._apply_breathing_progress(event)
                continue
            if event["kind"] == "space_map":
                self.scene_map.set_map(event["map"])
                continue
            if event["kind"] == "rescue_route":
                self._apply_rescue_route(event["route"])
                continue
            if event["kind"] == "rescue_briefing":
                self._apply_rescue_briefing(event["text"])
                continue
            self._apply_result(event)
        self._check_data_freshness()

    def _clear_current_metrics(self) -> None:
        for value in (self.walk_value, self.sit_value, self.fall_value):
            value.setText("--")

    def _on_entry_selected(self, x_m: float, y_m: float) -> None:
        """Map click: move the rescue entry and ask the runtime to re-plan."""
        self.bridge.request_set_rescue_entry(x_m, y_m)
        self.map_route_label.setText(f"入口已设为 ({x_m:.1f}, {y_m:.1f}) m，等待重新规划…")
        self.map_route_label.setStyleSheet("font-size: 13px; color: #86EFAC;")

    def _apply_rescue_route(self, route: dict[str, Any]) -> None:
        self.scene_map.set_route(route)
        if not route.get("reachable"):
            self.map_route_label.setText("入口到目标无可行路线：请检查环境地图或重新点击设置入口")
            self.map_route_label.setStyleSheet("font-size: 13px; color: #F87171;")
            return
        start = route.get("start") or (0.0, 0.0)
        goal = route.get("goal") or (0.0, 0.0)
        length = float(route.get("length_m", 0.0))
        eta = float(route.get("eta_s", 0.0))
        self.map_route_label.setText(
            f"搜救路线：{length:.1f} m · 预计 {eta:.0f} 秒 · "
            f"入口 ({start[0]:.1f},{start[1]:.1f}) → 目标 ({goal[0]:.1f},{goal[1]:.1f}) · "
            "点击地图可改入口"
        )
        self.map_route_label.setStyleSheet("font-size: 13px; color: #86EFAC;")

    def _apply_rescue_briefing(self, text: str) -> None:
        if not text:
            self.map_briefing_label.setVisible(False)
            return
        self.map_briefing_label.setText(f"AI 搜救简报：{text}")
        self.map_briefing_label.setVisible(True)

    def _check_data_freshness(self) -> None:
        if self._last_result_at is None:
            return
        age = max(0.0, time.monotonic() - self._last_result_at)
        if age <= 5.0:
            self.freshness_label.setText(f"判定数据有效 · {age:.1f} 秒前更新")
            self.freshness_label.setStyleSheet("font-size: 13px; color: #94A3B8;")
            return
        self.freshness_label.setText(f"超过 5 秒没有新判定 · 上次更新 {age:.0f} 秒前 · 历史结果不可作为当前状态")
        self.freshness_label.setStyleSheet("font-size: 13px; color: #FBBF24;")
        if not self._data_expired:
            self._data_expired = True
            self._clear_current_metrics()
            if self._alarm_active:
                self.state_value.setText("确认跌倒（历史告警，等待人工处理）")
            else:
                self.state_value.setText("数据已过期，无法判断")
                self.state_value.setStyleSheet("font-size: 28px; font-weight: 700; color: #FBBF24;")
            self.curve_title.setText(self.curve_title.text() + "（历史数据）")

    def _apply_mode_change(self, mode: str, status_text: str) -> None:
        """Show the mode, title and status before the next inference completes."""
        is_motion = mode in ("motion", "motion_mode")
        self._last_result_at = None
        self._data_expired = False
        self._clear_current_metrics()
        self.curve.values.clear()
        self.curve.update()
        self.freshness_label.setText("模式切换中，等待新的有效判定")
        color = "#38BDF8" if is_motion else "#A78BFA"
        self.mode_value.setText("\u8fd0\u52a8\u68c0\u6d4b" if is_motion else "\u751f\u547d\u4f53\u5f81\u68c0\u6d4b")
        self.mode_value.setStyleSheet(f"font-size: 20px; font-weight: 700; color: {color};")
        self.title_label.setText(
            "IWR1843 \u5ba4\u5185\u4eba\u5458\u8fd0\u52a8\u72b6\u6001\u68c0\u6d4b\u7cfb\u7edf"
            if is_motion else "IWR1843 \u5ba4\u5185\u4eba\u5458\u751f\u547d\u4f53\u5f81\u68c0\u6d4b\u7cfb\u7edf"
        )
        self.title_label.setStyleSheet(f"font-size: 24px; font-weight: 700; color: {color};")
        self.state_value.setText(status_text)
        self.state_value.setStyleSheet(f"font-size: 28px; font-weight: 700; color: {color};")
        self._set_motion_probability_visible(is_motion)
        self.curve_title.setText(
            "\u5b9e\u65f6\u7f6e\u4fe1\u5ea6\u66f2\u7ebf" if is_motion else "\u547c\u5438\u68c0\u6d4b\u8d8b\u52bf"
        )
        if not is_motion:
            self.window_progress_value.setText("0 / 64 \u5e27")
            self.absence_timer_value.setText("-- / 30 \u79d2")
            self.roi_process_value.setText("\u7b49\u5f85 Range Profile \u6570\u636e")

    def _apply_breathing_progress(self, event: dict[str, Any]) -> None:
        """Present original 5-frame warm-up and 64-frame window collection."""
        startup = int(event["startup_remaining"])
        collected = int(event["collected_frames"])
        required = int(event["required_frames"])
        if startup > 0:
            self.window_progress_value.setText(f"\u542f\u52a8\u5e27\u8df3\u8fc7\uff1a\u5269\u4f59 {startup} \u5e27")
            self.roi_process_value.setText("\u6b63\u5728\u7a33\u5b9a\u96f7\u8fbe\u6570\u636e")
        else:
            self.window_progress_value.setText(f"{collected} / {required} \u5e27")
            self.roi_process_value.setText(
                "\u6b63\u5728\u91c7\u96c6 64 \u5e27\u5e76\u8ddf\u8e2a\u52a8\u6001 ROI"
                if collected < required else "\u52a8\u6001 ROI \u8ddf\u8e2a\u4e2d\uff0c\u6bcf 16 \u5e27\u66f4\u65b0"
            )
        absence = event.get("no_breathing_seconds")
        self.absence_timer_value.setText(
            "-- / 30 \u79d2" if absence is None else f"{float(absence):.0f} / 30 \u79d2"
        )
        trend = event.get("trend_value")
        waveform = event.get("waveform")
        if waveform:
            self.curve.set_waveform(waveform)
        elif trend is not None:
            self.curve.append(float(trend))

    def _set_motion_probability_visible(self, visible: bool) -> None:
        """Breathing UI reports only presence/absence, never a probability."""
        self.result_frame.setVisible(visible)
        self.breathing_progress_frame.setVisible(not visible)
        self.curve_title.setVisible(True)
        self.curve.setVisible(True)

    def _apply_result(self, event: dict[str, Any]) -> None:
        self._last_result_at = event.get("produced_at", time.monotonic())
        self._data_expired = False
        mode = event["mode"]
        model_result = event["model_result"]
        parsed = event["parsed_result"]
        is_motion = mode in ("motion", "motion_mode")
        self.curve_title.setText("实时置信度曲线" if is_motion else "呼吸检测趋势")
        self._set_motion_probability_visible(is_motion)
        self.mode_value.setText("运动检测" if is_motion else "生命体征检测")
        mode_color = "#38BDF8" if is_motion else "#A78BFA"
        self.mode_value.setStyleSheet(f"font-size: 20px; font-weight: 700; color: {mode_color};")
        self.title_label.setText(
            "IWR1843 \u5ba4\u5185\u4eba\u5458\u8fd0\u52a8\u72b6\u6001\u68c0\u6d4b\u7cfb\u7edf"
            if is_motion else "IWR1843 \u5ba4\u5185\u4eba\u5458\u751f\u547d\u4f53\u5f81\u68c0\u6d4b\u7cfb\u7edf"
        )
        self.title_label.setStyleSheet(f"font-size: 24px; font-weight: 700; color: {mode_color};")
        self.state_value.setText({
            "ACTIVE_PERSON": "活动人员",
            "FALL_PERSON": "跌倒人员",
            "STATIC_PERSON": "静止生命人员",
            "DANGER_PERSON": "危险人员",
            "NO_PERSON": "未检测到人员",
        }.get(parsed.get("status"), "状态未知"))
        confirmation_status = {
            "SITTING_PERSON": "坐下人员（非跌倒）",
            "NORMAL_PERSON": "静止候选",
            "FALL_SUSPECT": "跌倒确认中",
        }.get(parsed.get("status"))
        if confirmation_status is not None:
            self.state_value.setText(confirmation_status)
        status = parsed.get("status", "")
        status_text = {
            "ACTIVE_PERSON": "活动人员",
            "SITTING_PERSON": "坐下人员",
            "NORMAL_PERSON": "静止候选",
            "FALL_SUSPECT": "跌倒确认中",
            "FALL_PERSON": "跌倒人员",
            "STATIC_PERSON": "静止生命人员",
            "NO_PERSON": "未检测到人员",
        }.get(status)
        if status_text is not None:
            self.state_value.setText(status_text)
        state_color = {
            "ACTIVE_PERSON": "#22C55E",
            "FALL_PERSON": "#EF4444",
            "SITTING_PERSON": "#FACC15",
        }.get(status, "#F8FAFC")
        # Breathing mode is a direct presence display, matching the original
        # Attention-CNN UI: green = breathing detected, red = no breathing.
        if not is_motion:
            if status == "STATIC_PERSON":
                self.state_value.setText("\u68c0\u6d4b\u5230\u547c\u5438\uff08\u6709\u4eba\u5b58\u5728\uff09")
                state_color = "#22C55E"
            elif status == "NO_PERSON":
                self.state_value.setText("\u672a\u68c0\u6d4b\u5230\u547c\u5438\uff08\u65e0\u547c\u5438\uff09")
                state_color = "#EF4444"
        self.state_value.setStyleSheet(
            f"font-size: 28px; font-weight: 700; color: {state_color};"
        )
        self._set_fall_alarm(status == "FALL_PERSON")
        self.walk_value.setText(self._percent(model_result.get("walk")))
        self.sit_value.setText(self._percent(model_result.get("sit")))
        self.fall_value.setText(self._percent(model_result.get("fall")))
        # The fourth TCN-LSTM class is retained for mode switching even when
        # this compact dashboard keeps the three action metrics visible.
        value = model_result.get("motion_score") if is_motion else model_result.get("breathing_probability")
        if value is not None:
            self.curve.append(float(value))

    @staticmethod
    def _percent(value: float | None) -> str:
        return "--" if value is None else f"{float(value) * 100:.1f}%"


class GuiThread(threading.Thread):
    """Run the complete Qt event loop separately from radar/model inference."""

    def __init__(self, bridge: DashboardBridge) -> None:
        super().__init__(name="pyqt-dashboard", daemon=True)
        self.bridge = bridge

    def run(self) -> None:
        app = QApplication([])
        window = MainWindow(self.bridge)
        window.show()
        app.exec_()

    def stop(self) -> None:
        self.bridge.close()
