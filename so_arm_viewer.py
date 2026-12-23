#!/usr/bin/env python3
"""Compact SO-ARM101 servo monitor and dual-camera viewer."""

from __future__ import annotations

import sys
import time

from PySide6.QtCore import QEvent, QSignalBlocker, QTimer, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QInputDialog,
    QPushButton,
    QSlider,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from so_arm_depth import DepthFrame, FAR_MM, MAX_DEPTH_AGE, NEAR_MM
from so_arm_hardware import CameraWorker, SERVO_IDS, ServoWorker
from so_arm_api import DashboardState, LocalAPIBridge, LocalAPIServer
from so_arm_api import JointTestActions, POSE_TOLERANCE_RAW
from so_arm_joint_tests import JointTestStore
from so_arm_limits import ServoLimitStore
from so_arm_poses import PoseStore


JOINT_NAMES = {
    1: "夹爪",
    2: "腕部旋转",
    3: "腕部俯仰",
    4: "肘部",
    5: "肩部俯仰",
    6: "肩部旋转",
}


APP_STYLE = """
QMainWindow, QWidget { background: #10151e; color: #e8edf5; }
QLabel { color: #e8edf5; }
QFrame#header, QGroupBox, QFrame#cameraCard {
    background: #171e2a; border: 1px solid #283244; border-radius: 12px;
}
QGroupBox { margin-top: 12px; padding: 14px 12px 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 5px; color: #a9b8cc; }
QComboBox, QSpinBox {
    background: #111823; border: 1px solid #344157; border-radius: 7px;
    padding: 7px 9px; min-height: 20px; color: #eef3fa;
}
QLineEdit { background: #111823; border: 1px solid #344157; border-radius: 7px; padding: 7px 9px; color: #9fb0c7; }
QComboBox QAbstractItemView { background: #171e2a; selection-background-color: #245fa8; }
QPushButton {
    background: #263449; border: 1px solid #394b64; border-radius: 7px;
    padding: 8px 14px; color: #eef3fa; font-weight: 600;
}
QPushButton:hover { background: #31435d; }
QPushButton:disabled { color: #687487; background: #1a222e; border-color: #293241; }
QPushButton#primaryButton { background: #2176d2; border-color: #3189e8; color: white; }
QPushButton#primaryButton:hover { background: #3189e8; }
QPushButton#primaryButton:disabled { background: #1a222e; border-color: #293241; color: #687487; }
QPushButton#disconnectButton { color: #ff9292; }
QPushButton#disconnectButton:disabled { color: #687487; }
QPushButton#emergencyButton { background: #c72437; border: 2px solid #ff7985; color: white; font-size: 16px; font-weight: 700; }
QPushButton#emergencyButton:hover { background: #e12e40; }
QPushButton#emergencyButton:pressed { background: #921728; }
QSlider::groove:horizontal { background: #2a3547; height: 6px; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #3689e8; border-radius: 3px; }
QSlider::handle:horizontal { background: #e8f2ff; border: 2px solid #3689e8; width: 15px; margin: -6px 0; border-radius: 8px; }
QTableWidget { background: #141b26; alternate-background-color: #192230; gridline-color: #283244; border: 1px solid #283244; border-radius: 8px; }
QTableWidget::item { padding: 7px 5px; }
QHeaderView::section { background: #202a39; color: #adbbcf; border: 0; border-right: 1px solid #2c3748; padding: 9px 5px; font-weight: 600; }
QScrollBar:vertical { background: #111823; width: 10px; }
QScrollBar::handle:vertical { background: #39475b; border-radius: 5px; min-height: 25px; }
"""


def make_label(text: str, color: str | None = None, size: int | None = None, bold: bool = False) -> QLabel:
    label = QLabel(text)
    rules = []
    if color:
        rules.append(f"color: {color}")
    if size:
        rules.append(f"font-size: {size}px")
    if bold:
        rules.append("font-weight: 700")
    if rules:
        label.setStyleSheet("; ".join(rules))
    return label


class CameraView(QLabel):
    """Map clicks through the actual displayed rectangle, excluding letterboxing."""

    picked = Signal(object)

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(140, 120)
        self.setStyleSheet("background: #0b1017; color: #718096; border-radius: 8px;")
        self.marker = None
        self.source_size = None

    def display(self, image: QImage) -> None:
        self.source_size = image.size()
        self.setPixmap(QPixmap.fromImage(image).scaled(
            self.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def image_rect(self):
        return QStyle.alignedRect(self.layoutDirection(), self.alignment(),
                                  self.pixmap().size(), self.contentsRect())

    def mousePressEvent(self, event) -> None:
        if not self.source_size or self.pixmap().isNull():
            return
        rect = self.image_rect()
        pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.RightButton:
            self.picked.emit(None)
        elif event.button() == Qt.MouseButton.LeftButton and rect.contains(pos):
            self.picked.emit(((pos.x() - rect.x()) * self.source_size.width() // rect.width(),
                              (pos.y() - rect.y()) * self.source_size.height() // rect.height()))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.marker is None or not self.source_size or self.pixmap().isNull():
            return
        rect = self.image_rect()
        x, y = self.marker
        x = rect.x() + int((x + 0.5) * rect.width() / self.source_size.width())
        y = rect.y() + int((y + 0.5) * rect.height() / self.source_size.height())
        painter = QPainter(self)
        for color, width in (("#000000", 3), ("#ffffff", 1)):
            painter.setPen(QPen(QColor(color), width))
            painter.drawLine(x - 7, y, x + 7, y)
            painter.drawLine(x, y - 7, x, y + 7)
        painter.end()


class CameraPanel(QFrame):
    def __init__(
        self,
        title: str,
        name: str,
        default_index: int,
        default_fourcc: str,
        state: DashboardState,
    ) -> None:
        super().__init__()
        self.setObjectName("cameraCard")
        self.name = name
        self.state = state
        self.worker: CameraWorker | None = None
        self.thread: QThread | None = None
        self._requested_stop = False
        self._stream_active = False
        self._depth: DepthFrame | None = None
        self._expiry = QTimer(self)
        self._expiry.setSingleShot(True)
        self._expiry.timeout.connect(self._expire_depth)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 11, 12, 12)
        layout.setSpacing(9)

        top = QHBoxLayout()
        top.addWidget(make_label(title, "#f1f5fb", 15, True))
        top.addStretch()
        self.depth_toggle = QCheckBox("显示深度")
        self.depth_toggle.hide()
        self.depth_toggle.toggled.connect(self._toggle_depth)
        top.addWidget(self.depth_toggle)
        self.status = make_label("未启动", "#8c9bb0", 11)
        self.status.setWordWrap(True)
        top.addWidget(self.status)
        layout.addLayout(top)

        views = QHBoxLayout()
        self.preview = CameraView("相机未启动")
        self.depth_preview = CameraView("等待深度帧…")
        self.depth_preview.hide()
        for view in (self.preview, self.depth_preview):
            views.addWidget(view, 1)
            view.picked.connect(self._pick_pixel)
        layout.addLayout(views, 1)
        self.depth_readout = make_label("", "#9ed8ff", 11)
        self.depth_readout.setWordWrap(True)
        self.depth_readout.hide()
        layout.addWidget(self.depth_readout)

        controls = QHBoxLayout()
        controls.addWidget(make_label("设备索引", "#a9b8cc"))
        self.index_input = QSpinBox()
        self.index_input.setRange(0, 32)
        self.index_input.setValue(default_index)
        controls.addWidget(self.index_input)
        controls.addWidget(make_label("格式", "#a9b8cc"))
        self.fourcc_combo = QComboBox()
        self.fourcc_combo.addItems(["MJPG", "YUYV"])
        self.fourcc_combo.setCurrentText(default_fourcc)
        controls.addWidget(self.fourcc_combo)
        controls.addWidget(make_label("640×480 · 30 fps", "#8493a8"))
        controls.addStretch()
        self.start_button = QPushButton("启动")
        self.start_button.setObjectName("primaryButton")
        self.stop_button = QPushButton("停止")
        self.stop_button.setEnabled(False)
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        layout.addLayout(controls)

        self.start_button.clicked.connect(self.start_camera)
        self.stop_button.clicked.connect(self.stop_camera)

    def start_camera(self) -> None:
        if self.thread is not None and self.thread.isRunning():
            return
        self._requested_stop = False
        self.preview.setText("正在打开摄像头…")
        self.status.setText("正在连接…")
        self.status.setStyleSheet("color: #e6c36a")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.index_input.setEnabled(False)
        self.fourcc_combo.setEnabled(False)
        self._stream_active = True
        self.state.set_camera_status(
            self.name,
            True,
            self.index_input.value(),
            self.fourcc_combo.currentText(),
            "正在连接…",
        )

        worker = CameraWorker(
            self.index_input.value(), 640, 480, 30, self.fourcc_combo.currentText()
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.frame_ready.connect(self._receive_frame)
        worker.status.connect(self.set_camera_status)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self.camera_finished)
        thread.finished.connect(thread.deleteLater)
        self.worker, self.thread = worker, thread
        thread.start()

    def _receive_frame(self, image, jpeg, depth, heat) -> None:
        worker = self.worker
        if worker is None or self._requested_stop:
            return
        try:
            self.show_frame(image, jpeg, depth, heat)
        finally:
            worker.frame_pending.clear()

    def show_frame(self, image: QImage, jpeg: bytes, depth: DepthFrame | None = None,
                   heat: QImage | None = None) -> None:
        if depth is not None and not depth.fresh():
            return
        self.preview.display(image)
        if jpeg:
            self.state.set_camera_frame(self.name, jpeg, depth)
        if depth is not None:
            if self._depth is None:
                self.depth_toggle.show()
                self.depth_readout.show()
                self.preview.setCursor(Qt.CursorShape.CrossCursor)
                self.depth_preview.setCursor(Qt.CursorShape.CrossCursor)
                self._expiry.start(int(MAX_DEPTH_AGE * 1000))
            self._depth = depth
            if self.depth_toggle.isChecked() and heat is not None:
                self.depth_preview.display(heat)
            self._update_measurement()
        elif self._depth is not None:
            self._clear_depth()

    def _toggle_depth(self, enabled: bool) -> None:
        if self.worker is not None:
            if enabled:
                self.worker.show_depth.set()
            else:
                self.worker.show_depth.clear()
        self.depth_preview.setVisible(enabled)
        if not enabled:
            self.depth_preview.setText("等待深度帧…")
        self._update_measurement()

    def _pick_pixel(self, pixel) -> None:
        if self._depth is None or not self._depth.fresh():
            return
        for view in (self.preview, self.depth_preview):
            view.marker = pixel
            view.update()
        self._update_measurement()

    def _update_measurement(self) -> None:
        depth = self._depth
        if depth is None:
            return
        pixel = self.preview.marker
        if pixel is None:
            text = "点击画面测距 · 右键清除"
            if self.depth_toggle.isChecked():
                text += f"  |  红近 {NEAR_MM} → 蓝远 {FAR_MM} mm · 黑色无深度"
        else:
            point = depth.point(*pixel)
            text = f"像素 {pixel} · "
            if point['valid']:
                x, y, z = point['xyz_mm']
                text += f"相机 XYZ ({x:.1f}, {y:.1f}, {z:.1f}) mm · 距离 {point['distance_mm']:.1f} mm"
            else:
                text += "无有效深度"
        if text != self.depth_readout.text():
            self.depth_readout.setText(text)

    def _expire_depth(self) -> None:
        if self._depth is None:
            return
        remaining = MAX_DEPTH_AGE - (time.monotonic() - self._depth.received)
        if remaining > 0:
            self._expiry.start(max(1, int(remaining * 1000)))
        else:
            self._clear_depth()
            self.preview.setText("深度帧已过期，等待相机…")

    def _clear_depth(self) -> None:
        self._expiry.stop()
        self._depth = None
        self.depth_toggle.setChecked(False)
        self.depth_toggle.hide()
        self.depth_readout.clear()
        self.depth_readout.hide()
        for view in (self.preview, self.depth_preview):
            view.marker = None
            view.unsetCursor()

    def set_camera_status(self, text: str, is_error: bool) -> None:
        self.status.setText(text)
        self.status.setStyleSheet("color: #ff8585" if is_error else "color: #70d49a")
        self.state.set_camera_status(
            self.name,
            self._stream_active,
            self.index_input.value(),
            self.fourcc_combo.currentText(),
            text,
        )
        pixmap = self.preview.pixmap()
        if is_error and (pixmap is None or pixmap.isNull()):
            self.preview.setText(text)

    def camera_finished(self) -> None:
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.index_input.setEnabled(True)
        self.fourcc_combo.setEnabled(True)
        self.worker = None
        self.thread = None
        self._stream_active = False
        self._clear_depth()
        self.preview.setText("相机未启动" if self._requested_stop else self.status.text())
        if self._requested_stop:
            self.status.setText("已停止")
            self.status.setStyleSheet("color: #8c9bb0")
        self.state.set_camera_status(
            self.name,
            False,
            self.index_input.value(),
            self.fourcc_combo.currentText(),
            self.status.text(),
        )

    def stop_camera(self) -> None:
        if self.worker is None or self.thread is None:
            return
        self._requested_stop = True
        self.stop_button.setEnabled(False)
        self._stream_active = False
        self._clear_depth()
        self.set_camera_status("正在停止…", False)
        self.worker.stop()
        self.thread.quit()


class MainWindow(QMainWindow):
    connect_requested = Signal(str)
    disconnect_requested = Signal()
    move_requested = Signal(int, int, int, int, str)
    pose_move_requested = Signal(object, int, int, str)
    limit_requested = Signal(int, int, int)
    hold_requested = Signal(str)
    emergency_requested = Signal()
    reset_requested = Signal()
    shutdown_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SO-ARM101 舵机与相机监看")
        self.resize(1540, 980)
        self.setMinimumSize(1120, 760)
        self.setStyleSheet(APP_STYLE)

        self.limit_store = ServoLimitStore()
        self.joint_test_store = JointTestStore()
        self.pose_store = PoseStore()
        self._last_snapshot: dict = {}
        self._captured_test_baselines: dict[int, dict[int, int]] = {}
        self._position_targets: dict[int, int] = {}
        self._multi_targets: dict[int, int] = {}
        self._estopped = False
        self._stop_pending = False
        self._preview: dict[int, tuple[int, int, float, float]] = {}
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(16)
        self._preview_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._preview_timer.timeout.connect(self._draw_preview)
        self._connecting = False
        self._disconnecting = False
        self._closing = False

        self.servo_thread = QThread(self)
        self.servo_worker = ServoWorker(self.limit_store.all())
        self.servo_worker.moveToThread(self.servo_thread)
        self.servo_thread.start()
        self.api_state = DashboardState()
        self.api_state.set_poses(self.pose_store.list())
        self.api_state.set_servo_limits(self.limit_store.all())
        self.api_state.set_joint_test_profiles(self.joint_test_store.list())
        self.api_bridge = LocalAPIBridge(self.api_state, self.servo_worker)
        self.joint_test_actions = JointTestActions(self.api_state, self.api_bridge)
        self.api_server = LocalAPIServer(
            self.api_state, self.api_bridge, self.joint_test_actions
        )
        self.connect_requested.connect(self.servo_worker.connect_port)
        self.disconnect_requested.connect(self.servo_worker.disconnect_port)
        self.move_requested.connect(self.servo_worker.move_servo)
        self.pose_move_requested.connect(self.servo_worker.move_pose)
        self.limit_requested.connect(self.servo_worker.set_servo_limit)
        self.hold_requested.connect(self.servo_worker.enable_all_hold)
        self.emergency_requested.connect(self.servo_worker.emergency_stop)
        self.reset_requested.connect(self.servo_worker.reset_emergency)
        self.servo_worker.emergency_finished.connect(self._emergency_finished)
        self.servo_worker.ai_targets_sent.connect(self._preview_ai_targets)
        self.shutdown_requested.connect(self.servo_worker.shutdown)
        self.servo_worker.connected.connect(self.update_connection)
        self.servo_worker.disconnect_finished.connect(self._finish_disconnect)
        self.servo_worker.sample_ready.connect(self.update_servo_table)
        self.servo_worker.drive_checked.connect(self._drive_checked)
        self.servo_worker.message.connect(self.show_message)
        self.servo_worker.command_completed.connect(self.handle_command_completed)
        self.servo_worker.hold_state.connect(self.handle_hold_state)

        root = QWidget()
        self.setCentralWidget(root)
        page = QVBoxLayout(root)
        page.setContentsMargins(18, 15, 18, 15)
        page.setSpacing(13)
        page.addWidget(self._build_header())
        self.stop_status = make_label("", "#ff959f", 13, True)
        self.stop_status.setWordWrap(True)
        self.stop_status.hide()
        page.addWidget(self.stop_status)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.servo_scroll = self._build_servo_area()
        splitter.addWidget(self.servo_scroll)
        splitter.addWidget(self._build_camera_area())
        splitter.setStretchFactor(0, 6)
        splitter.setStretchFactor(1, 5)
        page.addWidget(splitter, 1)

        self.message_label = make_label("刷新串口列表后选择机械臂对应的串口。", "#a9b8cc", 11)
        self.message_label.setWordWrap(True)
        page.addWidget(self.message_label)
        self._set_connected(False, "未连接")

        for widget_type in (QSlider, QSpinBox, QComboBox):
            for control in root.findChildren(widget_type):
                control.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                control.installEventFilter(self)
                if isinstance(control, QSpinBox):
                    control.lineEdit().installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt event name
        if event.type() == QEvent.Type.Wheel and isinstance(watched, (QSlider, QSpinBox, QComboBox, QLineEdit)):
            # Let the viewport handle the original wheel deltas, even during edits.
            if self.servo_scroll.isAncestorOf(watched):
                QApplication.sendEvent(self.servo_scroll.viewport(), event.clone())
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def _build_header(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("header")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(17, 13, 17, 13)
        title_box = QVBoxLayout()
        title_box.addWidget(make_label("SO-ARM101", "#f4f7fc", 23, True))
        title_box.addWidget(make_label("舵机控制台 · 状态监看 · 双相机预览", "#93a3b9", 12))
        layout.addLayout(title_box)
        layout.addStretch()
        self.ai_indicator = make_label("AI 关闭", "#93a3b9", 12, True)
        layout.addWidget(self.ai_indicator)
        self.connection_indicator = QLabel("●")
        self.connection_indicator.setStyleSheet("color: #718096; font-size: 16px")
        layout.addWidget(self.connection_indicator)
        self.connection_label = make_label("舵机串口未连接", "#a9b8cc", 12)
        layout.addWidget(self.connection_label)
        self.reset_button = QPushButton("解除急停")
        self.reset_button.hide()
        self.reset_button.clicked.connect(self._reset_emergency)
        layout.addWidget(self.reset_button)
        self.emergency_button = QPushButton("急停 · 全臂失能  Esc")
        self.emergency_button.setObjectName("emergencyButton")
        self.emergency_button.setMinimumHeight(48)
        self.emergency_button.setToolTip("立即切断 AI 并关闭六个舵机力矩，机械臂可能下坠、夹爪可能松开。")
        self.emergency_button.pressed.connect(self.emergency_stop)
        layout.addWidget(self.emergency_button)
        self.stop_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.stop_shortcut.setAutoRepeat(False)
        self.stop_shortcut.activated.connect(self.emergency_stop)
        return frame

    def _build_servo_area(self) -> QScrollArea:
        area = QWidget()
        layout = QVBoxLayout(area)
        layout.setContentsMargins(0, 0, 7, 0)
        layout.setSpacing(11)

        port_group = QGroupBox("舵机串口")
        port_layout = QHBoxLayout(port_group)
        self.port_combo = QComboBox()
        self.port_combo.setMinimumWidth(210)
        self.port_combo.addItem("先刷新并选择串口…", "")
        self.refresh_button = QPushButton("刷新端口")
        self.connect_button = QPushButton("连接")
        self.connect_button.setObjectName("primaryButton")
        self.disconnect_button = QPushButton("断开")
        self.disconnect_button.setToolTip("托稳机械臂，逐个关闭 ID 1–6 的力矩后断开串口。")
        self.disconnect_button.setObjectName("disconnectButton")
        self.disconnect_button.setEnabled(False)
        port_layout.addWidget(self.port_combo, 1)
        port_layout.addWidget(self.refresh_button)
        port_layout.addWidget(self.connect_button)
        port_layout.addWidget(self.disconnect_button)
        port_layout.addWidget(make_label("1,000,000 baud", "#8392a8"))
        layout.addWidget(port_group)
        self.refresh_button.clicked.connect(self.refresh_ports)
        self.connect_button.clicked.connect(self.connect_port)
        self.disconnect_button.clicked.connect(self.disconnect_port)

        api_group = QGroupBox("本机 AI 工具接口")
        api_layout = QVBoxLayout(api_group)
        api_controls = QHBoxLayout()
        api_key_row = QHBoxLayout()
        self.api_port_input = QSpinBox()
        self.api_port_input.setRange(1024, 65535)
        self.api_port_input.setValue(8765)
        self.api_toggle_button = QPushButton("启用接口")
        self.api_toggle_button.setObjectName("primaryButton")
        self.api_status_label = make_label("关闭 · 仅绑定 127.0.0.1", "#8493a8", 10)
        self.api_key_input = QLineEdit()
        self.api_key_input.setReadOnly(True)
        self.api_key_input.setPlaceholderText("启用后生成临时密钥")
        self.api_key_input.setMinimumWidth(165)
        self.api_copy_button = QPushButton("复制密钥")
        self.api_copy_button.setEnabled(False)
        api_controls.addWidget(make_label("端口", "#a9b8cc"))
        api_controls.addWidget(self.api_port_input)
        api_controls.addWidget(self.api_toggle_button)
        api_controls.addWidget(self.api_status_label, 1)
        api_key_row.addWidget(make_label("临时密钥", "#a9b8cc"))
        api_key_row.addWidget(self.api_key_input, 1)
        api_key_row.addWidget(self.api_copy_button)
        api_layout.addLayout(api_controls)
        api_layout.addLayout(api_key_row)
        layout.addWidget(api_group)
        self.api_toggle_button.clicked.connect(self.toggle_api)
        self.api_copy_button.clicked.connect(self.copy_api_key)

        status_group = QGroupBox("舵机实时状态 · ID 1–6")
        status_layout = QVBoxLayout(status_group)
        self.servo_table = QTableWidget(len(SERVO_IDS), 8)
        self.servo_table.setHorizontalHeaderLabels(
            ["舵机", "位置", "转速", "负载", "电压", "温度", "电流", "状态"]
        )
        self.servo_table.verticalHeader().setVisible(False)
        self.servo_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.servo_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.servo_table.setAlternatingRowColors(True)
        self.servo_table.horizontalHeader().setStretchLastSection(True)
        self.servo_table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.servo_table.setMinimumHeight(300)
        self.servo_table.setColumnWidth(0, 112)
        for column, width in enumerate([80, 74, 72, 76, 72, 82], start=1):
            self.servo_table.setColumnWidth(column, width)
        for row, servo_id in enumerate(SERVO_IDS):
            values = [f"ID {servo_id}  {JOINT_NAMES[servo_id]}"] + ["—"] * 7
            for col, value in enumerate(values):
                self.servo_table.setItem(row, col, self._table_item(value))
            self.servo_table.setRowHeight(row, 43)
        status_layout.addWidget(self.servo_table)
        layout.addWidget(status_group, 1)

        control_group = QGroupBox("单舵机位置控制")
        control_layout = QGridLayout(control_group)
        control_layout.setHorizontalSpacing(12)
        control_layout.setVerticalSpacing(11)
        control_layout.addWidget(make_label("目标舵机", "#a9b8cc"), 0, 0)
        self.servo_combo = QComboBox()
        for servo_id in SERVO_IDS:
            self.servo_combo.addItem(f"ID {servo_id} · {JOINT_NAMES[servo_id]}", servo_id)
        self.servo_combo.currentIndexChanged.connect(self.on_servo_selection_changed)
        control_layout.addWidget(self.servo_combo, 0, 1, 1, 2)
        control_layout.addWidget(make_label("目标位置", "#a9b8cc"), 1, 0)
        self.position_slider = QSlider(Qt.Orientation.Horizontal)
        self.position_slider.setRange(0, 4095)
        self.position_slider.setValue(2048)
        self.position_spin = QSpinBox()
        self.position_spin.setKeyboardTracking(False)
        self.position_spin.setRange(0, 4095)
        self.position_spin.setValue(2048)
        self.position_spin.setMinimumWidth(95)
        control_layout.addWidget(self.position_slider, 1, 1)
        control_layout.addWidget(self.position_spin, 1, 2)
        self.position_slider.valueChanged.connect(self.position_spin.setValue)
        self.position_spin.valueChanged.connect(self.position_slider.setValue)
        self.position_spin.valueChanged.connect(self.remember_position_target)
        self.position_slider.sliderPressed.connect(lambda: self._cancel_preview(self._selected_servo_id()))
        self.position_slider.sliderReleased.connect(lambda: self.position_slider.setValue(self.position_spin.value()))
        self.position_spin.lineEdit().textEdited.connect(lambda _: self._cancel_preview(self._selected_servo_id()))

        control_layout.addWidget(make_label("运动速度", "#a9b8cc"), 2, 0)
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(1, 1000)
        self.speed_spin.setValue(200)
        self.speed_spin.setSuffix(" raw")
        control_layout.addWidget(self.speed_spin, 2, 1)
        control_layout.addWidget(make_label("加速度", "#a9b8cc"), 2, 2)
        self.acceleration_spin = QSpinBox()
        self.acceleration_spin.setRange(1, 100)
        self.acceleration_spin.setValue(20)
        self.acceleration_spin.setSuffix(" raw")
        control_layout.addWidget(self.acceleration_spin, 2, 3)
        self.move_button = QPushButton("发送位置")
        self.move_button.setObjectName("primaryButton")
        self.move_button.setEnabled(False)
        control_layout.addWidget(self.move_button, 3, 3)
        self.move_help_label = make_label("位置命令状态检查中…", "#8493a8", 10)
        self.move_help_label.setWordWrap(True)
        control_layout.addWidget(self.move_help_label, 3, 0, 1, 3)
        self.hold_state_label = make_label("全臂保持：尚未启用", "#ffb36b", 10)
        self.hold_button = QPushButton("保持六舵机当前位置")
        self.hold_button.setEnabled(False)
        control_layout.addWidget(self.hold_state_label, 4, 0, 1, 3)
        control_layout.addWidget(self.hold_button, 4, 3)
        layout.addWidget(control_group)
        self.move_button.clicked.connect(self.send_position)
        self.hold_button.clicked.connect(self.request_all_hold)

        limits_group = QGroupBox("单舵机安全限位 · 每个 ID 独立设置")
        limits_layout = QGridLayout(limits_group)
        limits_layout.addWidget(make_label("最小位置", "#a9b8cc"), 0, 0)
        self.limit_min_slider = QSlider(Qt.Orientation.Horizontal)
        self.limit_min_slider.setRange(0, 4095)
        self.limit_min_spin = QSpinBox()
        self.limit_min_spin.setRange(0, 4095)
        limits_layout.addWidget(self.limit_min_slider, 0, 1)
        limits_layout.addWidget(self.limit_min_spin, 0, 2)
        limits_layout.addWidget(make_label("最大位置", "#a9b8cc"), 1, 0)
        self.limit_max_slider = QSlider(Qt.Orientation.Horizontal)
        self.limit_max_slider.setRange(0, 4095)
        self.limit_max_spin = QSpinBox()
        self.limit_max_spin.setRange(0, 4095)
        limits_layout.addWidget(self.limit_max_slider, 1, 1)
        limits_layout.addWidget(self.limit_max_spin, 1, 2)
        self.limit_status_label = make_label("未应用限位；位置命令已锁定。", "#ffb36b", 10)
        self.apply_limits_button = QPushButton("应用并保存限位")
        limits_layout.addWidget(self.limit_status_label, 2, 0, 1, 2)
        limits_layout.addWidget(self.apply_limits_button, 2, 2)
        layout.addWidget(limits_group)
        self.limit_min_slider.valueChanged.connect(self.limit_min_spin.setValue)
        self.limit_min_spin.valueChanged.connect(self.limit_min_slider.setValue)
        self.limit_max_slider.valueChanged.connect(self.limit_max_spin.setValue)
        self.limit_max_spin.valueChanged.connect(self.limit_max_slider.setValue)
        self.apply_limits_button.clicked.connect(self.apply_current_limits)

        multi_group = QGroupBox("六舵机快速调试 · 限位内同步目标")
        multi_layout = QGridLayout(multi_group)
        multi_layout.addWidget(make_label("舵机", "#8493a8", 10), 0, 0)
        multi_layout.addWidget(make_label("当前位置", "#8493a8", 10), 0, 1)
        multi_layout.addWidget(make_label("目标滑块", "#8493a8", 10), 0, 2)
        multi_layout.addWidget(make_label("目标值", "#8493a8", 10), 0, 3)
        self.multi_current_labels = {}
        self.multi_sliders = {}
        self.multi_spins = {}
        for row, servo_id in enumerate(SERVO_IDS, start=1):
            multi_layout.addWidget(
                make_label(f"ID {servo_id} · {JOINT_NAMES[servo_id]}", "#dce5f2", 10),
                row,
                0,
            )
            current_label = make_label("—", "#a9b8cc", 10)
            current_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.multi_current_labels[servo_id] = current_label
            multi_layout.addWidget(current_label, row, 1)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 4095)
            spin = QSpinBox()
            spin.setKeyboardTracking(False)
            spin.setRange(0, 4095)
            self.multi_sliders[servo_id] = slider
            self.multi_spins[servo_id] = spin
            slider.sliderPressed.connect(lambda sid=servo_id: self._cancel_preview(sid))
            slider.sliderReleased.connect(lambda s=slider, box=spin: s.setValue(box.value()))
            spin.lineEdit().textEdited.connect(lambda _, sid=servo_id: self._cancel_preview(sid))
            slider.valueChanged.connect(lambda value, sid=servo_id: self.set_multi_target(sid, value))
            spin.valueChanged.connect(lambda value, sid=servo_id: self.set_multi_target(sid, value))
            multi_layout.addWidget(slider, row, 2)
            multi_layout.addWidget(spin, row, 3)
        self.multi_status_label = make_label(
            "每行独立设置目标；同步按钮会按各自限位同时下发六个目标。",
            "#8493a8",
            10,
        )
        self.multi_status_label.setWordWrap(True)
        self.multi_send_button = QPushButton("同步发送六个目标")
        self.multi_send_button.setObjectName("primaryButton")
        self.multi_send_button.setEnabled(False)
        multi_layout.addWidget(self.multi_status_label, 7, 0, 1, 3)
        multi_layout.addWidget(self.multi_send_button, 7, 3)
        layout.addWidget(multi_group)
        self.multi_send_button.clicked.connect(self.send_multi_targets)

        pose_group = QGroupBox("已保存位姿")
        pose_layout = QHBoxLayout(pose_group)
        self.save_pose_button = QPushButton("保存当前六舵机位姿…")
        self.save_pose_button.setEnabled(False)
        self.pose_combo = QComboBox()
        self.pose_combo.setMinimumWidth(170)
        self.pose_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.rename_pose_button = QPushButton("改名…")
        self.delete_pose_button = QPushButton("删除…")
        self.delete_pose_button.setObjectName("disconnectButton")
        self.recall_pose_button = QPushButton("切换位姿")
        self.recall_pose_button.setObjectName("primaryButton")
        self.recall_pose_button.setEnabled(False)
        pose_layout.addWidget(self.save_pose_button)
        pose_layout.addWidget(self.pose_combo, 1)
        pose_layout.addWidget(self.rename_pose_button)
        pose_layout.addWidget(self.delete_pose_button)
        pose_layout.addSpacing(8)
        pose_layout.addWidget(self.recall_pose_button)
        layout.addWidget(pose_group)
        self.pose_combo.currentIndexChanged.connect(self._refresh_pose_controls)
        self.save_pose_button.clicked.connect(self.save_current_pose)
        self.rename_pose_button.clicked.connect(self.rename_selected_pose)
        self.delete_pose_button.clicked.connect(self.delete_selected_pose)
        self.recall_pose_button.clicked.connect(self.recall_selected_pose)
        self.refresh_pose_combo()

        test_group = QGroupBox("单舵机功能识别 · 安全试动")
        test_layout = QGridLayout(test_group)
        self.test_baseline_label = make_label("尚未记录六舵机基准位姿", "#ffb36b", 10)
        self.capture_test_baseline_button = QPushButton("记录当前为基准")
        test_layout.addWidget(self.test_baseline_label, 0, 0, 1, 2)
        test_layout.addWidget(self.capture_test_baseline_button, 0, 2)
        test_layout.addWidget(make_label("单关节试动位置", "#a9b8cc"), 1, 0)
        self.test_position_slider = QSlider(Qt.Orientation.Horizontal)
        self.test_position_slider.setRange(0, 4095)
        self.test_position_spin = QSpinBox()
        self.test_position_spin.setRange(0, 4095)
        test_layout.addWidget(self.test_position_slider, 1, 1)
        test_layout.addWidget(self.test_position_spin, 1, 2)
        self.test_position_slider.valueChanged.connect(self.test_position_spin.setValue)
        self.test_position_spin.valueChanged.connect(self.test_position_slider.setValue)
        test_layout.addWidget(make_label("功能备注", "#a9b8cc"), 2, 0)
        self.test_note_input = QLineEdit()
        self.test_note_input.setPlaceholderText("观察后填写，例如：控制夹爪开合")
        test_layout.addWidget(self.test_note_input, 2, 1, 1, 2)
        self.save_test_button = QPushButton("保存试动配置")
        self.run_test_button = QPushButton("仅试动此舵机")
        self.run_test_button.setObjectName("primaryButton")
        self.restore_test_button = QPushButton("确认并恢复基准位姿")
        self.restore_test_button.setEnabled(False)
        test_layout.addWidget(self.save_test_button, 3, 0)
        test_layout.addWidget(self.run_test_button, 3, 1)
        test_layout.addWidget(self.restore_test_button, 3, 2)
        self.test_phase_label = make_label("需要先设置限位、记录基准并保存试动配置。", "#8493a8", 10)
        test_layout.addWidget(self.test_phase_label, 4, 0, 1, 3)
        layout.addWidget(test_group)
        self.capture_test_baseline_button.clicked.connect(self.capture_test_baseline)
        self.save_test_button.clicked.connect(self.save_joint_test)
        self.run_test_button.clicked.connect(self.run_joint_test)
        self.restore_test_button.clicked.connect(self.restore_joint_test)
        self._load_selected_servo_settings()
        self._load_selected_joint_test()
        self._refresh_multi_controls()
        self._refresh_pose_controls()
        self._refresh_joint_test_controls()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(area)
        return scroll

    def _build_camera_area(self) -> QWidget:
        area = QWidget()
        layout = QVBoxLayout(area)
        layout.setContentsMargins(7, 0, 0, 0)
        layout.setSpacing(11)
        self.front_camera = CameraPanel("前置相机 · front", "front", 0, "MJPG", self.api_state)
        self.side_camera = CameraPanel("侧置相机 · side", "side", 6, "YUYV", self.api_state)
        layout.addWidget(self.front_camera, 1)
        layout.addWidget(self.side_camera, 1)
        return area

    @staticmethod
    def _table_item(text: str) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        return item

    def on_servo_selection_changed(self) -> None:
        self._load_selected_servo_settings()
        self._load_selected_joint_test()

    def _selected_servo_id(self) -> int:
        return int(self.servo_combo.currentData())

    def _load_selected_servo_settings(self) -> None:
        servo_id = self._selected_servo_id()
        limit = self.limit_store.get(servo_id)
        self.limit_min_spin.setValue(limit["min"])
        self.limit_max_spin.setValue(limit["max"])
        self.limit_status_label.setText(
            f"已应用并保存：{limit['min']}–{limit['max']}"
            if limit["configured"]
            else (
                "ID1 夹爪可先在 0–4095 内单独调试；也可应用限位。"
                if servo_id == 1
                else "未应用限位；该舵机的位置命令已锁定。"
            )
        )
        self.limit_status_label.setStyleSheet(
            "color: #70d49a; font-size: 10px"
            if limit["configured"]
            else "color: #ffb36b; font-size: 10px"
        )
        minimum, maximum = (limit["min"], limit["max"]) if limit["configured"] else (0, 4095)
        current = (self._last_snapshot.get(servo_id) or {}).get("position")
        remembered = self._position_targets.get(servo_id)
        if remembered is not None and minimum <= remembered <= maximum:
            target = remembered
            remember_target = True
        elif current is not None:
            target = max(minimum, min(current, maximum))
            remember_target = True
        else:
            target = max(minimum, min(remembered, maximum)) if remembered is not None else minimum
            remember_target = remembered is not None

        self.position_slider.blockSignals(True)
        self.position_spin.blockSignals(True)
        self.position_slider.setRange(minimum, maximum)
        self.position_spin.setRange(minimum, maximum)
        self.test_position_slider.setRange(minimum, maximum)
        self.test_position_spin.setRange(minimum, maximum)
        self.position_spin.setValue(target)
        displayed = self.multi_sliders[servo_id].value() if servo_id in self._preview else target
        self.position_slider.setValue(displayed)
        self.position_spin.blockSignals(False)
        self.position_slider.blockSignals(False)
        if remember_target:
            self._position_targets[servo_id] = target
        self.test_position_spin.setValue(target)
        self._update_move_button()

    def remember_position_target(self, position: int) -> None:
        if self.servo_combo.currentData() is not None:
            sid = self._selected_servo_id()
            self._cancel_preview(sid)
            self._position_targets[sid] = position

    def _preview_ai_targets(self, targets: dict[int, int], speed: int) -> None:
        """One notification per transmitted AI command. No bus traffic per frame."""
        if self._estopped or self._disconnecting or self._closing or not self.api_state.is_servo_connected():
            return
        selected = self._selected_servo_id()
        now = time.monotonic()
        for sid, goal in targets.items():
            slider, spin = self.multi_sliders[sid], self.multi_spins[sid]
            if not spin.minimum() <= goal <= spin.maximum():
                continue
            if slider.isSliderDown() or (spin.hasFocus() and spin.lineEdit().isModified()):
                continue
            if sid == selected and (self.position_slider.isSliderDown() or
                    (self.position_spin.hasFocus() and self.position_spin.lineEdit().isModified())):
                continue
            start = slider.value()
            if sid not in self._preview:
                measured = self._last_snapshot.get(sid, {}).get("position")
                if measured is not None:
                    start = max(slider.minimum(), min(measured, slider.maximum()))
            self._multi_targets[sid] = self._position_targets[sid] = goal
            with QSignalBlocker(spin):
                spin.setValue(goal)
            if sid == selected:
                with QSignalBlocker(self.position_spin):
                    self.position_spin.setValue(goal)
            # Raw speed is an approximation in position counts per second.
            duration = max(0.10, abs(goal - start) / max(1, speed))
            self._preview[sid] = (start, goal, now, duration)
        self._draw_preview()
        if self._preview and not self._preview_timer.isActive():
            self._update_ai_indicator()
            self._preview_timer.start()

    def _draw_preview(self) -> None:
        now = time.monotonic()
        selected = self._selected_servo_id()
        for sid, (start, goal, since, duration) in tuple(self._preview.items()):
            progress = min(1.0, (now - since) / duration)
            value = round(start + (goal - start) * progress)
            slider = self.multi_sliders[sid]
            # Never feed visual positions back into spin boxes or command targets.
            with QSignalBlocker(slider):
                slider.setValue(value)
            if sid == selected:
                with QSignalBlocker(self.position_slider):
                    self.position_slider.setValue(value)
            if progress >= 1.0 or start == goal:
                del self._preview[sid]
        if not self._preview:
            self._preview_timer.stop()
            self._update_ai_indicator()

    def _cancel_preview(self, sid: int) -> None:
        if self._preview.pop(sid, None) is None:
            return
        # An interrupted estimate is never a new target. A held slider stays
        # under the pointer until release, even if the user doesn't drag it.
        slider = self.multi_sliders[sid]
        if not slider.isSliderDown():
            with QSignalBlocker(slider):
                slider.setValue(self.multi_spins[sid].value())
        if sid == self._selected_servo_id() and not self.position_slider.isSliderDown():
            with QSignalBlocker(self.position_slider):
                self.position_slider.setValue(self.position_spin.value())
        if not self._preview:
            self._preview_timer.stop()
            self._update_ai_indicator()

    def _end_previews(self) -> None:
        for sid in tuple(self._preview):
            self._cancel_preview(sid)

    def _all_positions_within_limits(self, positions: dict[int, int]) -> bool:
        return all(
            self.limit_store.get(servo_id)["configured"]
            and self.limit_store.get(servo_id)["min"] <= positions.get(servo_id, -1)
            <= self.limit_store.get(servo_id)["max"]
            for servo_id in SERVO_IDS
        )

    def _current_positions(self) -> dict[int, int] | None:
        positions = {}
        for servo_id in SERVO_IDS:
            position = (self._last_snapshot.get(servo_id) or {}).get("position")
            if position is None:
                return None
            positions[servo_id] = int(position)
        return positions

    def _all_servos_stopped(self) -> bool:
        return all(
            (self._last_snapshot.get(servo_id) or {}).get("moving") == 0
            for servo_id in SERVO_IDS
        )

    def _update_move_button(self) -> None:
        servo_id = self._selected_servo_id()
        limit = self.limit_store.get(servo_id)
        value = self.position_spin.value()
        servo_ready = (self._last_snapshot.get(servo_id) or {}).get("position") is not None
        if self._estopped:
            reason = "急停已锁定，运动和使能已禁止。"
        elif not self.api_state.is_servo_connected():
            reason = "请先连接舵机串口。"
        elif not limit["configured"]:
            reason = (
                "ID1 夹爪可在 0–4095 内手动发送。"
                if servo_id == 1
                else f"请先为 ID {servo_id} 设置最小/最大限位并点击“应用并保存限位”。"
            )
        elif not limit["min"] <= value <= limit["max"]:
            reason = f"目标值超出 ID {servo_id} 的限位 [{limit['min']}, {limit['max']}]。"
        elif not servo_ready:
            reason = "位置反馈暂不可用；仍可按目标值尝试发送，动作结果无法由位置回读确认。"
        else:
            reason = "已就绪：发送前会尽可能保持其他关节，所选关节按速度/加速度插补到目标。"
        enabled = (
            not self._estopped and self.api_state.is_servo_connected()
            and self.api_state.single_position_allowed(servo_id, value)
        )
        self.move_button.setEnabled(enabled)
        self.move_button.setToolTip(reason)
        self.move_help_label.setText(reason)
        self.move_help_label.setStyleSheet(
            "color: #89cba5; font-size: 10px" if enabled else "color: #ffb36b; font-size: 10px"
        )
        self._update_hold_button()

    def _update_hold_button(self) -> None:
        connected = self.api_state.is_servo_connected()
        positions_ready = self._current_positions() is not None
        ready = not self._estopped and connected and positions_ready
        self.hold_button.setEnabled(ready)
        if not connected:
            reason = "请先连接舵机串口。"
        elif not positions_ready:
            reason = "六个舵机都需要有有效位置反馈。"
        else:
            reason = "使能前会先把各舵机保持目标设为当前位置。"
        self.hold_button.setToolTip(reason)

    def _refresh_multi_controls(self) -> None:
        connected = self.api_state.is_servo_connected()
        for servo_id in SERVO_IDS:
            limit = self.limit_store.get(servo_id)
            minimum, maximum = (limit["min"], limit["max"]) if limit["configured"] else (0, 4095)
            slider = self.multi_sliders[servo_id]
            spin = self.multi_spins[servo_id]
            if (spin.minimum(), spin.maximum()) != (minimum, maximum):
                with QSignalBlocker(slider), QSignalBlocker(spin):
                    slider.setRange(minimum, maximum)
                    spin.setRange(minimum, maximum)
                if not minimum <= self._multi_targets.get(servo_id, -1) <= maximum:
                    self._multi_targets.pop(servo_id, None)
            enabled = connected and limit["configured"]
            slider.setEnabled(enabled)
            spin.setEnabled(enabled)
        self._refresh_multi_feedback()

    def _refresh_multi_feedback(self) -> None:
        # Polling owns the measured labels, never an edit or a published target.
        for servo_id in SERVO_IDS:
            current = (self._last_snapshot.get(servo_id) or {}).get("position")
            if current is None:
                self.multi_current_labels[servo_id].setText("—")
            else:
                moving = (self._last_snapshot.get(servo_id) or {}).get("moving")
                self.multi_current_labels[servo_id].setText(
                    f"{current}" + (" · 运动中" if moving else "")
                )

                spin = self.multi_spins[servo_id]
                if (servo_id not in self._multi_targets and not spin.hasFocus()
                        and not self.multi_sliders[servo_id].isSliderDown()):
                    self.set_multi_target(servo_id, max(spin.minimum(), min(current, spin.maximum())))

        all_configured = self.api_state.all_limits_configured()
        self.multi_send_button.setEnabled(not self._estopped and self.api_state.is_servo_connected() and all_configured)
        if self._estopped:
            self.multi_status_label.setText("急停已锁定，禁止发送目标。")
        elif not all_configured:
            self.multi_status_label.setText("先为六个舵机分别设置并应用限位，之后即可用六个滑块快速调姿。")
        elif self._current_positions() is None:
            self.multi_status_label.setText("当前位置回读不全；仍可手动设置并发送六个限位内目标，但无法确认实际到位状态。")
        else:
            self.multi_status_label.setText("滑块目标均受对应舵机限位约束；点击同步发送后六个关节按慢速参数运动。")

    def set_multi_target(self, servo_id: int, value: int) -> None:
        slider = self.multi_sliders[servo_id]
        spin = self.multi_spins[servo_id]
        if not spin.minimum() <= value <= spin.maximum():
            return
        self._cancel_preview(servo_id)
        self._multi_targets[servo_id] = value
        with QSignalBlocker(slider), QSignalBlocker(spin):
            if slider.value() != value:
                slider.setValue(value)
            if spin.value() != value:
                spin.setValue(value)

    def send_multi_targets(self) -> None:
        if not self.multi_send_button.isEnabled():
            self.show_message("请先连接串口并为六个舵机分别设置限位。", True)
            return
        for spin in self.multi_spins.values():
            spin.interpretText()
        positions = {servo_id: self.multi_spins[servo_id].value() for servo_id in SERVO_IDS}
        if not self._all_positions_within_limits(positions):
            self.show_message("目标超出已应用限位，请检查六行目标值。", True)
            return
        self._end_previews()
        self._multi_targets.update(positions)
        self.pose_move_requested.emit(
            positions,
            self.speed_spin.value(),
            self.acceleration_spin.value(),
            "multi-slider",
        )
        self.show_message("正在同步发送六个目标…", False)

    def request_all_hold(self) -> None:
        if not self.hold_button.isEnabled():
            self.show_message("请先连接串口并读到六个舵机的位置。", True)
            return
        self._end_previews()
        self.hold_state_label.setText("全臂保持：正在锁定六个当前位置…")
        self.hold_requested.emit("ui-hold")

    def handle_hold_state(self, enabled: bool, message: str) -> None:
        if self._estopped and enabled:
            return
        self.api_state.set_torque_hold(enabled, message)
        self.hold_state_label.setText(
            "全臂保持：已使能" if enabled else f"全臂保持：{message}"
        )
        self.hold_state_label.setStyleSheet(
            "color: #70d49a; font-size: 10px"
            if enabled
            else "color: #ffb36b; font-size: 10px"
        )
        normal_states = {"尚未启用", "串口断开，保持状态未知"}
        self.show_message(message, not enabled and message not in normal_states)

    def apply_current_limits(self) -> None:
        servo_id = self._selected_servo_id()
        minimum, maximum = self.limit_min_spin.value(), self.limit_max_spin.value()
        if minimum >= maximum:
            self.show_message("限位无效：最小位置必须小于最大位置。", True)
            return
        if minimum == 0 and maximum == 4095:
            answer = QMessageBox.warning(
                self,
                "应用全范围",
                "0–4095 是舵机完整范围，不会提供有效的行程约束。仍要将它设为该舵机限位吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            self.limit_store.set(servo_id, minimum, maximum)
        except (OSError, ValueError) as exc:
            self.show_message(f"保存限位失败：{exc}", True)
            return
        self._cancel_preview(servo_id)
        self.api_state.set_servo_limits(self.limit_store.all())
        self.limit_requested.emit(servo_id, minimum, maximum)
        self._load_selected_servo_settings()
        self._load_selected_joint_test()
        self._refresh_multi_controls()
        self._refresh_pose_controls()
        self._refresh_joint_test_controls()
        self.show_message(f"已为舵机 ID {servo_id} 应用并保存限位 [{minimum}, {maximum}]。", False)

    def _load_selected_joint_test(self) -> None:
        servo_id = self._selected_servo_id()
        profile = self.joint_test_store.get(servo_id)
        if profile is not None:
            self._captured_test_baselines[servo_id] = {
                int(key): value for key, value in profile["baseline_positions"].items()
            }
            self.test_position_spin.setValue(profile["test_position"])
            self.speed_spin.setValue(profile.get("speed", 200))
            self.acceleration_spin.setValue(profile.get("acceleration", 20))
            self.test_note_input.setText(profile.get("function_note", ""))
            self.test_baseline_label.setText(
                f"已记录六舵机基准：{profile.get('saved_at', '')}"
            )
            self.test_baseline_label.setStyleSheet("color: #70d49a; font-size: 10px")
        else:
            captured = self._captured_test_baselines.get(servo_id)
            self.test_note_input.clear()
            if captured is None:
                self.test_baseline_label.setText("尚未记录六舵机基准位姿")
                self.test_baseline_label.setStyleSheet("color: #ffb36b; font-size: 10px")
            else:
                self.test_baseline_label.setText("基准已记录：ID 1–6 的当前读数（尚未保存）")
                self.test_baseline_label.setStyleSheet("color: #70d49a; font-size: 10px")
            current = (self._last_snapshot.get(servo_id) or {}).get("position")
            limit = self.limit_store.get(servo_id)
            fallback = current if current is not None else limit["min"]
            self.test_position_spin.setValue(
                max(limit["min"], min(limit["max"], fallback))
            )
        self._refresh_joint_test_controls()

    def capture_test_baseline(self) -> None:
        positions = self._current_positions()
        if positions is None:
            self.show_message("需要连接串口并读到全部六个舵机的位置。", True)
            return
        if not self._all_servos_stopped():
            self.show_message("请等六个舵机停止后再记录基准位姿。", True)
            return
        if not self._all_positions_within_limits(positions):
            self.show_message("请先为六个舵机设置限位，并确认当前位置都在限位范围内。", True)
            return
        servo_id = self._selected_servo_id()
        self._captured_test_baselines[servo_id] = positions
        self.test_baseline_label.setText("基准已记录：ID 1–6 的当前读数")
        self.test_baseline_label.setStyleSheet("color: #70d49a; font-size: 10px")
        self._refresh_joint_test_controls()
        self.show_message(f"已为 ID {servo_id} 的试动记录当前六舵机基准位姿。", False)

    def save_joint_test(self) -> None:
        servo_id = self._selected_servo_id()
        baseline = self._captured_test_baselines.get(servo_id)
        if baseline is None:
            self.show_message("请先记录当前六舵机基准位姿。", True)
            return
        test_position = self.test_position_spin.value()
        limit = self.limit_store.get(servo_id)
        if not self._all_positions_within_limits(baseline):
            self.show_message("基准位姿超出一个或多个舵机限位，请调整后重新记录。", True)
            return
        if not limit["configured"] or not limit["min"] <= test_position <= limit["max"]:
            self.show_message("试动目标必须在该舵机已应用的限位范围内。", True)
            return
        if test_position == baseline[servo_id]:
            self.show_message("试动目标与基准位置相同，请选择另一个安全位置。", True)
            return
        try:
            profile = self.joint_test_store.save(
                servo_id,
                baseline,
                test_position,
                self.speed_spin.value(),
                self.acceleration_spin.value(),
                self.test_note_input.text(),
            )
        except (OSError, ValueError) as exc:
            self.show_message(f"保存试动配置失败：{exc}", True)
            return
        self.api_state.upsert_joint_test_profile(profile)
        self._load_selected_joint_test()
        self.show_message(f"已保存 ID {servo_id} 的试动配置，AI 接口现可读取并启动试动。", False)

    def _refresh_joint_test_controls(self) -> None:
        servo_id = self._selected_servo_id()
        profile = self.joint_test_store.get(servo_id)
        baseline = self._captured_test_baselines.get(servo_id)
        positions = self._current_positions()
        limits_ready = self.api_state.all_limits_configured()
        baseline_ready = baseline is not None and self._all_positions_within_limits(baseline)
        current_ready = positions is not None and self._all_positions_within_limits(positions)
        current_stopped = self._all_servos_stopped()
        limit = self.limit_store.get(servo_id)
        test_target = self.test_position_spin.value()
        target_ready = (
            limit["configured"]
            and limit["min"] <= test_target <= limit["max"]
            and baseline is not None
            and baseline.get(servo_id) != test_target
        )
        self.capture_test_baseline_button.setEnabled(
            self.api_state.is_servo_connected() and current_ready and current_stopped
        )
        self.save_test_button.setEnabled(baseline_ready and target_ready)

        phase = self.api_state.joint_test(servo_id)
        phase = phase.get("phase", "ready") if phase else "ready"
        baseline_match = bool(
            positions is not None
            and baseline is not None
            and all(abs(positions[i] - baseline[i]) <= POSE_TOLERANCE_RAW for i in SERVO_IDS)
        )
        can_run = (
            profile is not None
            and current_ready
            and current_stopped
            and limits_ready
            and baseline_match
            and phase in ("ready", "baseline_restored")
            and self.api_state.position_allowed(servo_id, profile["test_position"])
        )
        can_restore = (
            profile is not None
            and self.api_state.is_servo_connected()
            and limits_ready
            and self._all_positions_within_limits(
                {int(key): value for key, value in profile["baseline_positions"].items()}
            )
        )
        self.run_test_button.setEnabled(not self._estopped and can_run)
        self.restore_test_button.setEnabled(not self._estopped and can_restore)
        if phase:
            state = self.api_state.joint_test(servo_id)
        else:
            state = None
        if state:
            self.test_phase_label.setText(f"AI 试动状态：{phase} · {state.get('phase_message', '')}")
        elif not limits_ready:
            self.test_phase_label.setText("先为六个舵机分别设置并应用限位，再启用安全试动。")
        elif profile is None:
            self.test_phase_label.setText("记录基准、设置试动位置并保存后，AI 可读取该测试配置。")
        else:
            self.test_phase_label.setText("准备就绪：单舵机试动会严格限制在已设置范围内。")

    def run_joint_test(self) -> None:
        servo_id = self._selected_servo_id()
        profile = self.joint_test_store.get(servo_id)
        if profile is None or not self.run_test_button.isEnabled():
            self.show_message("当前不能安全启动试动；请检查基准位姿、六舵机读数和限位。", True)
            return
        answer = QMessageBox.question(
            self,
            "确认单舵机试动",
            f"只移动 ID {servo_id}（{JOINT_NAMES[servo_id]}）到 {profile['test_position']}，其余舵机保持当前目标。继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes or self._estopped:
            return
        self._cancel_preview(servo_id)
        self.api_state.set_joint_test_phase(servo_id, "moving_to_test", "正在移动选定舵机到试动目标。")
        self._refresh_joint_test_controls()
        self.move_requested.emit(
            servo_id,
            profile["test_position"],
            profile["speed"],
            profile["acceleration"],
            f"joint-test-run:{servo_id}",
        )

    def restore_joint_test(self) -> None:
        servo_id = self._selected_servo_id()
        profile = self.joint_test_store.get(servo_id)
        if profile is None or not self.restore_test_button.isEnabled():
            self.show_message("当前不能恢复：请检查已保存的基准位姿和限位。", True)
            return
        positions = {int(key): value for key, value in profile["baseline_positions"].items()}
        self._end_previews()
        self.api_state.set_joint_test_phase(servo_id, "restoring", "正在同步恢复六舵机基准位姿。")
        self._refresh_joint_test_controls()
        self.pose_move_requested.emit(
            positions,
            profile["speed"],
            profile["acceleration"],
            f"joint-test-restore:{servo_id}",
        )

    def handle_command_completed(self, request_id: str, success: bool, message: str) -> None:
        if request_id.startswith("joint-test-run:"):
            servo_id = int(request_id.rsplit(":", 1)[1])
            self.api_state.set_joint_test_phase(
                servo_id,
                "observing" if success else "ready",
                "试动目标已发送，可观察相机画面并确认关节作用。" if success else message,
            )
        elif request_id.startswith("joint-test-restore:"):
            servo_id = int(request_id.rsplit(":", 1)[1])
            self.api_state.set_joint_test_phase(
                servo_id,
                "restoring" if success else "observing",
                "正在同步恢复六舵机基准位姿。" if success else message,
            )
        self._refresh_joint_test_controls()

    def refresh_ports(self) -> None:
        current = self.port_combo.currentData()
        self.port_combo.clear()
        self.port_combo.addItem("选择串口…", "")
        try:
            from serial.tools import list_ports

            ports = sorted(list_ports.comports(), key=lambda port: port.device)
            for port in ports:
                description = f" · {port.description}" if port.description else ""
                self.port_combo.addItem(f"{port.device}{description}", port.device)
            if current:
                index = self.port_combo.findData(current)
                if index >= 0:
                    self.port_combo.setCurrentIndex(index)
            self.show_message(f"发现 {len(ports)} 个串口。请确认所选端口连接的是从臂控制板。", False)
        except Exception as exc:
            self.show_message(f"读取串口列表失败：{exc}", True)

    def connect_port(self) -> None:
        if self._connecting or self._disconnecting or self._closing or self.api_state.is_servo_connected():
            return
        port = self.port_combo.currentData()
        if not port:
            self.show_message("请先刷新并选择串口。", True)
            return
        self._connecting = True
        self.connect_button.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.port_combo.setEnabled(False)
        self.connection_label.setText("正在连接舵机串口…")
        self.connection_indicator.setStyleSheet("color: #e6c36a; font-size: 16px")
        self.connect_requested.emit(port)

    def disconnect_port(self) -> None:
        if self._disconnecting or self._closing or not self.api_state.is_servo_connected():
            return
        self._request_disconnect(close_after=False)

    def _request_disconnect(self, close_after: bool) -> None:
        self.servo_worker.pause_commands(True)
        answer = QMessageBox.question(
            self,
            "关闭六个舵机的力矩并断开串口",
            "失能后机械臂可能下坠，夹爪可能松开。\n"
            "请先放稳负载并托住或固定机械臂。\n\n"
            "已做好支撑，确认关闭 ID 1–6 的力矩并断开串口吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self.servo_worker.pause_commands(False)
            return
        self._disconnecting = True
        self._end_previews()
        self._closing = close_after
        self.centralWidget().setEnabled(False)
        status = "正在关闭 ID 1–6 的力矩，请继续托稳机械臂…"
        self.api_state.set_servo_connection(False, None, status)
        self.connection_label.setText(status)
        self.disconnect_requested.emit()

    def _finish_disconnect(self, message: str, failed: bool) -> None:
        self.show_message(message, failed)
        if failed:
            QMessageBox.warning(self, "请检查舵机失能和串口状态", message)
        self._disconnecting = False
        if self._closing:
            self._start_shutdown()
        else:
            self.centralWidget().setEnabled(True)

    def update_connection(self, connected: bool, text: str) -> None:
        self._connecting = False
        if connected and self._disconnecting:
            return  # The window was closed while the port was opening.
        self.api_state.set_servo_connection(
            connected,
            self.port_combo.currentData() if connected else None,
            text,
        )
        self._set_connected(connected, text)
        if not connected:
            self._end_previews()
            self._clear_servo_table()
            self._last_snapshot = {}
        self._refresh_pose_controls()
        self._refresh_joint_test_controls()
        self._refresh_multi_controls()
        self.show_message(text, not connected and text != "串口已断开")

    def _set_connected(self, connected: bool, text: str) -> None:
        self.connection_label.setText(text if connected else ("舵机串口未连接" if text == "未连接" else text))
        self.connection_indicator.setStyleSheet(
            f"color: {'#63d594' if connected else '#718096'}; font-size: 16px"
        )
        self.port_combo.setEnabled(not connected)
        self.refresh_button.setEnabled(not connected)
        self.connect_button.setEnabled(not connected)
        self.disconnect_button.setEnabled(connected)
        self._update_move_button()

    def _drive_checked(self, sid: int, target: int, writes: int, confirmed: bool) -> None:
        if not (self._estopped or self._disconnecting or self._closing):
            self.api_state.set_drive_check(sid, target, writes, confirmed)

    def update_servo_table(self, snapshot: dict, sampled_at: float | None = None) -> None:
        if self._disconnecting or self._closing:
            return
        self._last_snapshot = snapshot
        self.api_state.set_servo_snapshot(snapshot, sampled_at)
        selected_id = self._selected_servo_id()
        for servo_id in SERVO_IDS:
            if servo_id in self._position_targets:
                continue
            if servo_id == selected_id and (self.position_spin.hasFocus() or self.position_slider.isSliderDown()):
                continue
            position = (snapshot.get(servo_id) or {}).get("position")
            if position is None:
                continue
            limit = self.limit_store.get(servo_id)
            minimum, maximum = (limit["min"], limit["max"]) if limit["configured"] else (0, 4095)
            target = max(minimum, min(position, maximum))
            self._position_targets[servo_id] = target
            if servo_id == selected_id:
                self.position_slider.blockSignals(True)
                self.position_spin.blockSignals(True)
                self.position_slider.setValue(target)
                self.position_spin.setValue(target)
                self.position_spin.blockSignals(False)
                self.position_slider.blockSignals(False)
        for row, servo_id in enumerate(SERVO_IDS):
            values = snapshot.get(servo_id, {})
            raw = values.get("position")
            display = [
                f"ID {servo_id}  {JOINT_NAMES[servo_id]}",
                str(raw) if raw is not None else "—",
                str(values.get("speed")) if values.get("speed") is not None else "—",
                str(values.get("load")) if values.get("load") is not None else "—",
                f"{values['voltage'] / 10.0:.1f} V" if values.get("voltage") is not None else "—",
                f"{values['temperature']} °C" if values.get("temperature") is not None else "—",
                f"{values['current'] * 6.5:.1f} mA" if values.get("current") is not None else "—",
                (
                    "运动中" if values.get("moving") else "静止"
                ) if values.get("moving") is not None else "未响应",
            ]
            for column, text in enumerate(display):
                item = self._table_item(text)
                if column == 7:
                    item.setForeground(QColor("#70d49a" if values.get("moving") else "#a9b8cc"))
                if values.get("error"):
                    item.setToolTip(values["error"])
                self.servo_table.setItem(row, column, item)
        self._update_move_button()
        self._refresh_pose_controls()
        self._refresh_joint_test_controls()
        self._refresh_multi_feedback()

    def _clear_servo_table(self) -> None:
        for row, servo_id in enumerate(SERVO_IDS):
            values = [f"ID {servo_id}  {JOINT_NAMES[servo_id]}"] + ["—"] * 7
            for column, text in enumerate(values):
                self.servo_table.setItem(row, column, self._table_item(text))

    def send_position(self) -> None:
        if self._estopped:
            return
        if not self.api_state.is_servo_connected():
            self.show_message("请先连接舵机串口。", True)
            return
        servo_id = self._selected_servo_id()
        self.position_spin.interpretText()
        position = self.position_spin.value()
        if not self.api_state.single_position_allowed(servo_id, position):
            self.show_message("该舵机尚未应用有效限位，或目标位置超出限位范围。", True)
            return
        speed = self.speed_spin.value()
        acceleration = self.acceleration_spin.value()
        self._position_targets[servo_id] = position
        self.set_multi_target(servo_id, position)
        self.show_message(f"正在发送 ID {servo_id} → {position}…", False)
        self.move_requested.emit(servo_id, position, speed, acceleration, "")

    def refresh_pose_combo(self, selected_name: str | None = None) -> None:
        poses = self.pose_store.list()
        with QSignalBlocker(self.pose_combo):
            self.pose_combo.clear()
            for pose in poses:
                self.pose_combo.addItem(pose["name"], pose["name"])
            if selected_name:
                index = self.pose_combo.findData(selected_name)
                if index >= 0:
                    self.pose_combo.setCurrentIndex(index)
        self.api_state.set_poses(poses)
        self._refresh_pose_controls()

    def _refresh_pose_controls(self) -> None:
        positions = self._current_positions()
        command_ready = (
            self.api_state.is_servo_connected()
            and self.api_state.all_limits_configured()
        )
        self.save_pose_button.setEnabled(
            command_ready
            and positions is not None
            and self._all_positions_within_limits(positions)
            and self._all_servos_stopped()
        )
        selected_name = self.pose_combo.currentData()
        selected = self.pose_store.get(selected_name) if selected_name else None
        self.rename_pose_button.setEnabled(selected is not None)
        self.delete_pose_button.setEnabled(selected is not None)
        selected_positions = (
            {int(key): value for key, value in selected["positions"].items()}
            if selected else None
        )
        self.recall_pose_button.setEnabled(
            not self._estopped and command_ready
            and selected_positions is not None
            and self._all_positions_within_limits(selected_positions)
        )

    def save_current_pose(self) -> None:
        positions = self._current_positions()
        if (
            positions is None
            or not self._all_positions_within_limits(positions)
            or not self._all_servos_stopped()
        ):
            self.show_message("需要六个舵机都有有效位置，且当前位置均在已应用限位内。", True)
            return
        current_name = self.pose_combo.currentText()
        name, accepted = QInputDialog.getText(
            self,
            "保存当前位姿",
            "位姿名称（例如：安全初始位姿）：",
            text=current_name,
        )
        if not accepted or not name.strip():
            return
        if self.pose_store.get(name.strip()) is not None:
            answer = QMessageBox.question(
                self,
                "覆盖位姿",
                f"位姿“{name.strip()}”已存在，要用当前六舵机位置覆盖吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            pose = self.pose_store.save(
                name,
                positions,
                self.speed_spin.value(),
                self.acceleration_spin.value(),
            )
        except (OSError, ValueError) as exc:
            self.show_message(f"保存位姿失败：{exc}", True)
            return
        self.refresh_pose_combo(pose["name"])
        self.show_message(f"已保存位姿“{pose['name']}”，包含舵机 ID 1–6 的当前位置。", False)

    def rename_selected_pose(self) -> None:
        name = self.pose_combo.currentData()
        if not name:
            return
        new_name, accepted = QInputDialog.getText(self, "位姿改名", "新名称：", text=name)
        if not accepted or new_name.strip() == name:
            return
        try:
            pose = self.pose_store.rename(name, new_name)
        except (OSError, ValueError) as exc:
            self.show_message(f"位姿改名失败：{exc}", True)
            return
        self.refresh_pose_combo(pose["name"])
        self.show_message(f"已将位姿“{name}”改名为“{pose['name']}”。", False)

    def delete_selected_pose(self) -> None:
        name = self.pose_combo.currentData()
        if not name:
            return
        answer = QMessageBox.question(
            self, "删除位姿", f"确定删除已保存的位姿“{name}”吗？此操作无法撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.pose_store.delete(name)
        except (OSError, ValueError) as exc:
            self.show_message(f"删除位姿失败：{exc}", True)
            return
        self.refresh_pose_combo()
        self.show_message(f"已删除位姿“{name}”。", False)

    def recall_selected_pose(self) -> None:
        if self._estopped:
            return
        if not self.api_state.is_servo_connected():
            self.show_message("请先连接舵机串口。", True)
            return
        name = self.pose_combo.currentData()
        pose = self.pose_store.get(name) if name else None
        if pose is None:
            self.show_message("请先选择一个已保存位姿。", True)
            return
        positions = {int(key): value for key, value in pose["positions"].items()}
        if not self.api_state.all_limits_configured() or not self._all_positions_within_limits(positions):
            self.show_message("此位姿包含超出当前舵机限位的目标，已阻止切换。", True)
            return
        self._position_targets.update(positions)
        self.position_spin.setValue(positions[self._selected_servo_id()])
        for sid, value in positions.items():
            self.set_multi_target(sid, value)
        self.show_message(f"正在切换位姿“{name}”…", False)
        self.pose_move_requested.emit(
            positions,
            pose.get("speed", 200),
            pose.get("acceleration", 20),
            "",
        )

    def _update_ai_indicator(self) -> None:
        if self._estopped:
            self.ai_indicator.setText("急停 · AI 已切断")
        elif self.api_server.running:
            self.ai_indicator.setText("AI 已启用 · 滑块为估算" if self._preview else "AI 已启用")
        else:
            self.ai_indicator.setText("AI 关闭 · 滑块为估算" if self._preview else "AI 关闭")
        color = "#ff959f" if self._estopped else ("#70d49a" if self.api_server.running else "#93a3b9")
        self.ai_indicator.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 700")

    def _close_api(self) -> None:
        self.api_server.stop()
        self.api_key_input.clear()
        self.api_key_input.setPlaceholderText("启用后生成临时密钥")
        self.api_copy_button.setEnabled(False)
        self.api_port_input.setEnabled(True)
        self.api_toggle_button.setText("启用接口")
        self.api_status_label.setText("关闭 · 仅绑定 127.0.0.1")
        self.api_status_label.setStyleSheet("color: #8493a8")
        self._update_ai_indicator()

    def _refresh_stop_controls(self) -> None:
        self.api_toggle_button.setEnabled(not self._estopped)
        self.reset_button.setVisible(self._estopped)
        self.reset_button.setEnabled(self._estopped and not self._stop_pending)
        self._update_move_button()
        self._refresh_multi_feedback()
        self._refresh_pose_controls()
        self._refresh_joint_test_controls()
        self._update_ai_indicator()

    def emergency_stop(self) -> None:
        if self._stop_pending or self._closing:
            return
        # Set the thread-safe gate synchronously, before any GUI or HTTP work.
        self.servo_worker.latch_emergency()
        self._estopped = self._stop_pending = True
        self.emergency_requested.emit()
        self.api_state.clear_drive_checks()
        self._end_previews()
        self.stop_status.setText("急停已锁定 · 正在关闭六个舵机的力矩，注意机械臂下坠和夹爪松开。")
        self.stop_status.show()
        self._close_api()
        self._refresh_stop_controls()

    def _emergency_finished(self, status: str, failed: bool) -> None:
        self._stop_pending = False
        self.stop_status.setText("急停已锁定 · " + status + (" 可再次按急停重试。" if failed else ""))
        self.reset_button.setEnabled(True)

    def _reset_emergency(self) -> None:
        if not self._estopped or self._stop_pending:
            return
        self.reset_requested.emit()
        self._estopped = False
        self.stop_status.hide()
        self._refresh_stop_controls()
        self.show_message("已解除急停，未发送运动或使能指令。AI 接口需重新启用。", False)

    def toggle_api(self) -> None:
        if self._estopped:
            return
        if self.api_server.running:
            self._close_api()
            self.show_message("本地 AI 接口已关闭。", False)
            return
        try:
            token = self.api_server.start(self.api_port_input.value())
            self._update_ai_indicator()
            self.api_key_input.setText(token)
            self.api_copy_button.setEnabled(True)
            self.api_port_input.setEnabled(False)
            self.api_toggle_button.setText("关闭接口")
            self.api_status_label.setText(f"运行中 · http://127.0.0.1:{self.api_port_input.value()}")
            self.api_status_label.setStyleSheet("color: #70d49a")
            self.show_message("本地 AI 接口已启用。将密钥通过 Authorization: Bearer 发送给 AI 工具。", False)
        except OSError as exc:
            self.show_message(f"无法启动本地 AI 接口：{exc}", True)

    def copy_api_key(self) -> None:
        if self.api_key_input.text():
            QApplication.clipboard().setText(self.api_key_input.text())
            self.show_message("AI API 临时密钥已复制到剪贴板。", False)

    def show_message(self, text: str, is_error: bool) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(
            f"color: {'#ff8585' if is_error else '#89cba5'}; font-size: 11px"
        )

    def _start_shutdown(self) -> None:
        self._closing = True
        self._end_previews()
        self.centralWidget().setEnabled(False)
        self.shutdown_requested.emit()
        self.api_server.stop()
        self.front_camera.stop_camera()
        self.side_camera.stop_camera()
        QTimer.singleShot(0, self._finish_shutdown)

    def _threads_stopped(self) -> bool:
        return (self.servo_thread.wait(0) and self.front_camera.thread is None
                and self.side_camera.thread is None)

    def _finish_shutdown(self) -> None:
        if self._threads_stopped():
            self.close()
        else:
            QTimer.singleShot(50, self._finish_shutdown)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt event name
        if self._disconnecting:
            self._closing = True
            event.ignore()
        elif self._closing:
            if self._threads_stopped():
                super().closeEvent(event)
            else:
                event.ignore()
        else:
            event.ignore()
            if self.api_state.is_servo_connected() or self._connecting:
                self._request_disconnect(close_after=True)
            else:
                self._start_shutdown()


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("SO-ARM101 Servo Viewer")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
