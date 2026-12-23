"""Background workers for the SO-ARM101 servo bus and camera streams."""

from __future__ import annotations

import struct
import threading
import time
from dataclasses import dataclass, field

from PySide6.QtCore import QObject, Signal

from so_arm_depth import DepthFrame, capture_rgbd, realsense_usb


SERVO_IDS = tuple(range(1, 7))
SERVO_BAUD = 1_000_000
# SMS/STS registers 40–47: enable, acceleration, position, time, speed.
_DRIVE = struct.Struct("<BBHHH")
# Registers 56–70. The holes are reserved/unused by this viewer.
_TELEMETRY = struct.Struct("<HHHBBxxBxxH")


@dataclass
class _Motion:
    request_id: str
    description: str
    targets: dict[int, int]
    speed: int
    acceleration: int
    hold: bool = False
    sent_at: float = field(default_factory=time.monotonic)
    pending: set[int] = field(init=False)
    retry_pending: set[int] = field(default_factory=set)
    retried: set[int] = field(default_factory=set)
    read_again: set[int] = field(default_factory=set)
    unconfirmed: set[int] = field(default_factory=set)
    failures: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.pending = set(self.targets)


class ServoWorker(QObject):
    connected = Signal(bool, str)
    # QVariantMap (Signal(dict)) cannot transport the integer servo IDs.
    sample_ready = Signal(object, float)
    # ID, requested position, successful bus writes (0 clears an old check), verified.
    drive_checked = Signal(int, int, int, bool)
    ai_targets_sent = Signal(object, int)
    emergency_finished = Signal(str, bool)
    disconnect_finished = Signal(str, bool)
    message = Signal(str, bool)
    command_completed = Signal(str, bool, str)
    hold_state = Signal(bool, str)

    def __init__(self, servo_limits: dict[int, dict] | None = None) -> None:
        super().__init__()
        self.port_handler = None
        self.servo_handler = None
        self.poll_timer = None
        self._poll_snapshot: dict[int, dict] = {}
        self._checks: dict[int, _Motion] = {}
        self._confirmed: set[int] = set()
        self._commanded: set[int] = set()
        self._commands_paused = threading.Event()
        # Separate from an ordinary disconnect: reconnecting must not clear this.
        self._emergency = threading.Event()
        self._stop_lock = threading.Lock()
        self._release_pending = False
        self.latest_snapshot: dict[int, dict] = {}
        self.servo_limits = servo_limits or {
            servo_id: {"min": 0, "max": 4095, "configured": False}
            for servo_id in SERVO_IDS
        }

    def set_servo_limit(self, servo_id: int, minimum: int, maximum: int) -> None:
        self.servo_limits[servo_id] = {
            "min": minimum,
            "max": maximum,
            "configured": True,
        }
        motion = self._checks.get(servo_id)
        if motion and not minimum <= motion.targets[servo_id] <= maximum:
            self._finish_check(servo_id, "限位已修改，停止校验和补发")

    def _position_allowed(self, servo_id: int, position: int) -> bool:
        limit = self.servo_limits.get(servo_id, {})
        if servo_id == 1 and not limit.get("configured"):
            return 0 <= position <= 4095
        return bool(
            limit.get("configured")
            and limit.get("min", 0) <= position <= limit.get("max", 4095)
        )

    def connect_port(self, port_name: str) -> None:
        if self.port_handler is not None:
            self.message.emit("请先断开当前串口。", True)
            return
        self.hold_state.emit(False, "尚未启用")
        try:
            from scservo_sdk.port_handler import PortHandler
            from scservo_sdk.sms_sts import sms_sts

            self.port_handler = PortHandler(port_name)
            if not self.port_handler.openPort():
                raise OSError(f"无法打开串口 {port_name}")
            if not self.port_handler.setBaudRate(SERVO_BAUD):
                raise OSError(f"无法将 {port_name} 设置为 {SERVO_BAUD} 波特率")
            self.servo_handler = sms_sts(self.port_handler)
            from PySide6.QtCore import QTimer

            self.poll_timer = QTimer(self)
            self.poll_timer.setSingleShot(True)
            self.poll_timer.timeout.connect(self._bus_step)
            self.poll_timer.start(1)
        except Exception as exc:
            # Opening a port is not permission to release the arm.
            self._stop_polling()
            self._close_port()
            self.connected.emit(False, f"串口连接失败：{exc}")
            return
        self.connected.emit(True, f"已连接 {port_name} · 1 Mbps")

    def pause_commands(self, paused: bool) -> None:
        # The GUI may set this event while the worker is polling. Only the
        # worker thread ever touches the SDK, timer or serial port.
        if paused:
            self._commands_paused.set()
        else:
            self._commands_paused.clear()

    def latch_emergency(self) -> None:
        # Called directly from the GUI, including while a serial read is in progress.
        with self._stop_lock:
            self._emergency.set()
            self._release_pending = True

    def reset_emergency(self) -> None:
        # A second press can overtake an earlier reset queued behind a serial read.
        with self._stop_lock:
            if not self._release_pending:
                self._emergency.clear()

    def emergency_stop(self) -> None:
        """Serial-thread half of the stop. Leave the port open for observation."""
        self.latch_emergency()
        pending = list(self._checks.values())
        self._checks.clear()
        self._commanded.clear()
        self._confirmed.clear()
        self._poll_snapshot.clear()
        failed = True
        if self.servo_handler is None:
            status = "串口未连接，无法确认 ID 1–6 失能。"
        else:
            try:
                failures = self._emergency_release()
                failed = bool(failures)
                status = ("未确认失能：" + "、".join(failures) + "。请检查供电和机械臂。"
                          if failed else "ID 1–6 力矩均已读回为 0。")
            except Exception as exc:
                self._reset_busy()
                status = f"无法确认 ID 1–6 失能：{exc}"
        for motion in pending:
            if motion.pending:
                motion.pending.clear()
                self.command_completed.emit(motion.request_id, False, "急停：取消运动校验和补发。")
        self.hold_state.emit(False, status)
        with self._stop_lock:
            self._release_pending = False
        self.emergency_finished.emit(status, failed)
        if self.poll_timer is not None:
            self.poll_timer.start(10)

    def _emergency_release(self) -> list[str]:
        from scservo_sdk.scservo_def import COMM_SUCCESS
        from scservo_sdk.sms_sts import SMS_STS_TORQUE_ENABLE as torque

        # Send all six zeros before waiting for any reply. A missing ID must not
        # delay torque-off for a different joint that's still applying pressure.
        params = [byte for sid in SERVO_IDS for byte in (sid, 0)]
        self._reset_busy()
        try:
            sent = self.servo_handler.syncWriteTxOnly(torque, 1, params, len(params)) == COMM_SUCCESS
        except Exception:
            self._reset_busy()
            sent = False
        failures = []
        for sid in SERVO_IDS:
            # If the group write failed, or the readback is missing/nonzero,
            # retry the individual disable and verify the register itself.
            for attempt in range(2):
                try:
                    if not sent or attempt:
                        self.servo_handler.write1ByteTxRx(sid, torque, 0)
                    data, result, error = self.servo_handler.readTxRx(sid, torque, 1)
                    value = data[0] if len(data) == 1 else None
                    if result == COMM_SUCCESS and error == 0 and value == 0:
                        break
                    detail = f"通信 {result}，错误 {error}" if result or error else f"力矩 {value}"
                except Exception as exc:
                    self._reset_busy()
                    detail = str(exc)
            else:
                failures.append(f"ID {sid}（{detail}）")
        return failures

    def _stop_polling(self) -> None:
        if self.poll_timer is not None:
            self.poll_timer.stop()
            self.poll_timer.deleteLater()
            self.poll_timer = None
        for sid in list(self._checks):
            self._finish_check(sid, "串口断开，校验已取消")
        self._poll_snapshot.clear()

    def _close_port(self) -> str:
        try:
            if self.port_handler is not None:
                self.port_handler.closePort()
        except Exception as exc:
            return f"关闭串口失败：{exc}"
        finally:
            self.servo_handler = None
            self.port_handler = None
            self.latest_snapshot = {}
            self._confirmed.clear()
            self._commanded.clear()
        return ""

    def _disable_all_torque(self) -> list[str]:
        from scservo_sdk.scservo_def import COMM_SUCCESS
        from scservo_sdk.sms_sts import SMS_STS_TORQUE_ENABLE

        failures = []
        # A manual move can enable one or more joints without full-arm hold.
        for servo_id in SERVO_IDS:
            try:
                # The Seeed SDK can leave its busy flag set after an I/O exception.
                if getattr(self.port_handler, "is_using", False):
                    self.port_handler.is_using = False
                result, error = self.servo_handler.write1ByteTxRx(servo_id, SMS_STS_TORQUE_ENABLE, 0)
                if result != COMM_SUCCESS or error != 0:
                    failures.append(f"ID {servo_id}（通信 {result}，舵机错误 {error}）")
            except Exception as exc:
                failures.append(f"ID {servo_id}（{exc}）")
        return failures

    def disconnect_port(self) -> None:
        self._stop_polling()
        failures = []
        had_servos = self.servo_handler is not None
        try:
            if had_servos:
                failures = self._disable_all_torque()
        except Exception as exc:
            failures = [f"ID 1–6（{exc}）"]
        finally:
            close_error = self._close_port()
            self.pause_commands(False)

        if failures:
            torque_status = "以下舵机未确认失能：" + "、".join(failures) + "。请继续托稳机械臂。"
        elif had_servos:
            torque_status = "ID 1–6 均已确认力矩关闭命令。"
        else:
            torque_status = "未建立舵机连接，未发送失能命令。"
        port_status = close_error or "串口已断开"
        self.connected.emit(False, port_status)
        self.hold_state.emit(False, torque_status)
        self.disconnect_finished.emit(f"{port_status}。{torque_status}", bool(close_error or failures))

    def _bus_step(self) -> None:
        """Yield to queued GUI/API commands between serial transactions."""
        if self.poll_timer is None or self.servo_handler is None:
            return
        with self._stop_lock:
            if self._release_pending:
                return  # The queued stop restarts monitoring after torque-off.
        if self._commands_paused.is_set():
            self.poll_timer.start(50)
            return
        if self._checks:
            sid = next(iter(self._checks))
            try:
                self._check_drive(sid)
            except Exception as exc:
                self._reset_busy()
                self._finish_check(sid, f"校验异常：{exc}")
            self.poll_timer.start(6)
            return

        sid = SERVO_IDS[len(self._poll_snapshot)]
        try:
            values = self._read_telemetry(sid)
        except Exception as exc:
            self._reset_busy()
            values = {"error": str(exc)}
        self._poll_snapshot[sid] = values
        if len(self._poll_snapshot) == len(SERVO_IDS):
            self.latest_snapshot, self._poll_snapshot = self._poll_snapshot, {}
            self.sample_ready.emit(self.latest_snapshot, time.monotonic())
            self.poll_timer.start(600)
        else:
            self.poll_timer.start(2)

    def _reset_busy(self) -> None:
        # The SDK does not clear this flag when serial.read/write raises.
        if self.port_handler is not None:
            self.port_handler.is_using = False

    def _read_telemetry(self, sid: int) -> dict:
        from scservo_sdk.scservo_def import COMM_SUCCESS
        from scservo_sdk.sms_sts import SMS_STS_PRESENT_POSITION_L

        data, result, error = self.servo_handler.readTxRx(sid, SMS_STS_PRESENT_POSITION_L, _TELEMETRY.size)
        if result != COMM_SUCCESS or len(data) != _TELEMETRY.size:
            return {"error": f"状态回读失败（通信 {result}，长度 {len(data)}）"}
        pos, speed, load, volts, temp, moving, current = _TELEMETRY.unpack(bytes(data))
        signed = self.servo_handler.scs_tohost
        values = {
            "position": signed(pos, 15), "speed": signed(speed, 15), "load": signed(load, 15),
            "voltage": volts, "temperature": temp, "moving": moving, "current": signed(current, 15),
        }
        if error:
            values["error"] = f"舵机错误 {error}"
            values["fault"] = error
            if sid in self._confirmed:
                self._confirmed.discard(sid)
                self.hold_state.emit(False, f"ID {sid} 报错 {error}，请检查舵机。")
        return values

    def _reject(self, request_id: str, message: str) -> None:
        self.message.emit(message, True)
        self.command_completed.emit(request_id, False, message)

    def _ready(self, request_id: str) -> bool:
        if self._emergency.is_set():
            self._reject(request_id, "急停已锁定，禁止运动和使能。")
        elif self._commands_paused.is_set():
            self._reject(request_id, "正在断开串口，已暂停舵机命令。")
        elif self.servo_handler is None:
            self._reject(request_id, "请先连接舵机串口。")
        else:
            return True
        return False

    def _hold_positions(self, ids, *, optional: bool = False) -> dict[int, int]:
        """A reading needs a limit check only when reused as a hold target."""
        from scservo_sdk.scservo_def import COMM_SUCCESS

        positions = {}
        for sid in ids:
            if self._commands_paused.is_set() or self._emergency.is_set():
                raise RuntimeError("已暂停舵机命令")
            if optional and self.latest_snapshot.get(sid, {}).get("fault"):
                continue
            pos, result, error = self.servo_handler.ReadPos(sid)
            if result != COMM_SUCCESS or error or not 0 <= pos <= 4095:
                if optional:
                    continue
                raise RuntimeError(f"ID {sid} 当前位置无效（{result}/{error}）")
            if self.servo_limits[sid]["configured"] and not self._position_allowed(sid, pos):
                # Never move an unrelated resting joint to the limit implicitly.
                if optional:
                    continue
                raise RuntimeError(f"ID {sid} 的读数 {pos} 不能作为保持目标，请先发送限位内目标或切换位姿")
            positions[sid] = pos
        return positions

    def enable_all_hold(self, request_id: str = "") -> None:
        if not self._ready(request_id):
            return
        try:
            positions = self._hold_positions(SERVO_IDS)
        except Exception as exc:
            self._reset_busy()
            self._reject(request_id, f"无法保持全臂：{exc}")
            return
        self._send_motion(_Motion(request_id, "全臂保持", positions, 100, 20, hold=True))

    def move_servo(
        self,
        servo_id: int,
        position: int,
        speed: int,
        acceleration: int = 20,
        request_id: str = "",
    ) -> None:
        if not self._ready(request_id):
            return
        if not self._position_allowed(servo_id, position):
            limit = self.servo_limits.get(servo_id, {})
            if limit.get("configured"):
                message = (
                    f"目标位置 {position} 超出舵机 ID {servo_id} 的已设置限位 "
                    f"[{limit.get('min')}, {limit.get('max')}]。"
                )
            else:
                message = f"舵机 ID {servo_id} 尚未设置并应用安全限位。"
            self.message.emit(message, True)
            self.command_completed.emit(request_id, False, message)
            return
        # Never freeze a previously commanded joint at an intermediate position.
        targets = {servo_id: position}
        if all(self.latest_snapshot.get(i, {}).get("position") is not None for i in SERVO_IDS):
            others = [i for i in SERVO_IDS if i != servo_id and i not in self._commanded]
            try:
                targets.update(self._hold_positions(others, optional=True))
            except Exception as exc:
                self._reset_busy()
                self.hold_state.emit(False, f"其他关节未锁定：{exc}")
        self._send_motion(_Motion(request_id, f"ID {servo_id} → {position}", targets, speed, acceleration),
                          selected_id=servo_id)

    def move_pose(
        self,
        positions: dict[int, int],
        speed: int,
        acceleration: int,
        request_id: str = "",
    ) -> None:
        if not self._ready(request_id):
            return

        for servo_id in SERVO_IDS:
            if (not self.servo_limits.get(servo_id, {}).get("configured")
                    or not self._position_allowed(servo_id, positions.get(servo_id, -1))):
                limit = self.servo_limits.get(servo_id, {})
                if limit.get("configured"):
                    message = (
                        f"舵机 ID {servo_id} 的目标超出已设置限位 "
                        f"[{limit.get('min')}, {limit.get('max')}]。"
                    )
                else:
                    message = f"舵机 ID {servo_id} 尚未设置并应用安全限位。"
                self.message.emit(message, True)
                self.command_completed.emit(request_id, False, message)
                return

        targets = {i: positions[i] for i in SERVO_IDS}
        self._send_motion(_Motion(request_id, "六舵机位姿", targets, speed, acceleration))

    def _write_drive(self, motion: _Motion, ids) -> None:
        from scservo_sdk.scservo_def import COMM_SUCCESS
        from scservo_sdk.sms_sts import SMS_STS_TORQUE_ENABLE

        # Use sync write even for one ID: no unconsumed write replies can
        # collide with a subsequent command or be mistaken for a read reply.
        params = []
        for sid in ids:
            params.append(sid)
            params.extend(_DRIVE.pack(1, motion.acceleration, motion.targets[sid], 0, motion.speed))
        if self._commands_paused.is_set() or self._emergency.is_set():
            raise RuntimeError("已暂停舵机命令")
        result = self.servo_handler.syncWriteTxOnly(SMS_STS_TORQUE_ENABLE, _DRIVE.size, params, len(params))
        if result != COMM_SUCCESS:
            raise OSError(f"串口发送错误 {result}")

    def _send_motion(self, motion: _Motion, selected_id: int | None = None) -> None:
        for sid in motion.targets:
            fault = self.latest_snapshot.get(sid, {}).get("fault")
            if fault:
                self._reject(motion.request_id, f"ID {sid} 舵机报错 {fault}，已阻止发送。")
                return
        for sid in motion.targets:
            if sid in self._checks:
                self._finish_check(sid, "已由新目标替换")
            self.drive_checked.emit(sid, motion.targets[sid], 0, False)
        self._confirmed.difference_update(motion.targets)
        try:
            self._write_drive(motion, motion.targets)
        except Exception as exc:
            self._reset_busy()
            self.hold_state.emit(False, "力矩状态未确认")
            self._reject(motion.request_id, f"{motion.description} 发送失败：{exc}")
            return
        self._commanded.update(motion.targets)
        self._checks.update(dict.fromkeys(motion.targets, motion))
        self._poll_snapshot.clear()
        if motion.request_id.startswith("api:") and not self._emergency.is_set():
            # Incidental holds during a single-joint command are not new user targets.
            targets = (dict(motion.targets) if selected_id is None
                       else {selected_id: motion.targets[selected_id]})
            self.ai_targets_sent.emit(targets, motion.speed)
        self.message.emit(f"{motion.description} 已发送，正在核对目标和力矩…", False)
        self.poll_timer.start(15)

    def _check_drive(self, sid: int) -> None:
        from scservo_sdk.scservo_def import COMM_SUCCESS, COMM_RX_TIMEOUT, COMM_RX_CORRUPT
        from scservo_sdk.sms_sts import SMS_STS_TORQUE_ENABLE

        motion = self._checks[sid]
        if sid in motion.retry_pending:
            # A separate event-loop turn lets new goals, limits and disconnect
            # cancel a retry, even if they arrived during the previous read.
            if time.monotonic() - motion.sent_at > 1.0:
                self._finish_check(sid, "目标不符，补发已过期")
                return
            self._write_drive(motion, [sid])
            motion.retry_pending.remove(sid)
            motion.retried.add(sid)
            return

        data, result, error = self.servo_handler.readTxRx(sid, SMS_STS_TORQUE_ENABLE, 4)
        if error:
            self._finish_check(sid, f"舵机报错 {error}")
        elif result in (COMM_RX_TIMEOUT, COMM_RX_CORRUPT) or (result == COMM_SUCCESS and len(data) != 4):
            if sid in motion.read_again:
                motion.unconfirmed.add(sid)
                self._finish_check(sid)
            else:
                motion.read_again.add(sid)
                self._checks[sid] = self._checks.pop(sid)  # Check other joints first.
        elif result != COMM_SUCCESS:
            self._finish_check(sid, f"通信错误 {result}")
        else:
            enabled, _, goal = struct.unpack("<BBH", bytes(data))
            if enabled == 1 and goal == motion.targets[sid]:
                self._confirmed.add(sid)
                self._finish_check(sid)
            elif sid in motion.retried or enabled not in (0, 1):
                self._finish_check(sid, f"力矩 {enabled}，目标 {goal}，预期 {motion.targets[sid]}")
            else:
                motion.retry_pending.add(sid)
                self._checks[sid] = self._checks.pop(sid)

    def _finish_check(self, sid: int, failure: str = "") -> None:
        motion = self._checks.pop(sid)
        motion.pending.remove(sid)
        self.drive_checked.emit(sid, motion.targets[sid], 2 if sid in motion.retried else 1,
                                not failure and sid in self._confirmed)
        if failure:
            motion.failures.append(f"ID {sid} {failure}")
        if motion.pending:
            return
        parts = [motion.description]
        if motion.retried:
            parts.append("已补发 ID " + "、".join(map(str, sorted(motion.retried))))
        if motion.failures:
            parts.extend(motion.failures)
        if motion.unconfirmed:
            parts.append("未收到有效回包：ID " + "、".join(map(str, sorted(motion.unconfirmed))))
        confirmed = sorted(motion.targets.keys() & self._confirmed)
        verified = not motion.failures and not motion.unconfirmed
        if verified:
            parts.append("目标和力矩已确认，实际到位请看当前位置")
        elif confirmed:
            parts.append("已确认 ID " + "、".join(map(str, confirmed)))
        message = "；".join(parts)
        # An unacknowledged manual send is still allowed; explicit hold needs proof.
        success = verified if motion.hold else not motion.failures
        missing = [str(i) for i in SERVO_IDS if i not in self._confirmed]
        hold = "力矩已确认" if not missing else "未确认 ID " + "、".join(missing)
        self.hold_state.emit(not missing, hold)
        self.message.emit(message, not verified)
        self.command_completed.emit(motion.request_id, success, message)

    def shutdown(self) -> None:
        try:
            if self.port_handler is not None or self.servo_handler is not None:
                self.disconnect_port()
        finally:
            self.thread().quit()


class CameraWorker(QObject):
    # RGB image, optional API JPEG, corresponding Z16 sample, optional heat map.
    frame_ready = Signal(object, bytes, object, object)
    status = Signal(str, bool)
    finished = Signal()

    def __init__(self, index: int, width: int, height: int, fps: int, fourcc: str) -> None:
        super().__init__()
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.stop_event = threading.Event()
        self.show_depth = threading.Event()
        self.frame_pending = threading.Event()
        self._last_jpeg = 0.0
        self._rgbd_started = False

    def stop(self) -> None:
        self.stop_event.set()

    def _publish(self, frame, depth: DepthFrame | None = None) -> None:
        import cv2
        from PySide6.QtGui import QImage

        # If the UI is busy, drop previews rather than queueing old RGB-D pairs.
        if self.stop_event.is_set() or self.frame_pending.is_set():
            return
        if depth is not None and not self._rgbd_started:
            self._rgbd_started = True
            self.status.emit(f"{depth.model} · RGB + 深度", False)

        def image(bgr):
            height, width = bgr.shape[:2]
            return QImage(bgr.data, width, height, bgr.strides[0], QImage.Format.Format_BGR888).copy()

        jpeg = b""
        now = time.monotonic()
        if now - self._last_jpeg >= 0.2:
            encoded, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if encoded:
                jpeg = buffer.tobytes()
                self._last_jpeg = now
        heat = image(depth.colorize()) if depth is not None and self.show_depth.is_set() else None
        self.frame_pending.set()
        self.frame_ready.emit(image(frame), jpeg, depth, heat)

    def run(self) -> None:
        capture = None
        try:
            import cv2

            usb = realsense_usb(self.index)
            fallback = ""
            if usb is not None:
                try:
                    capture_rgbd(usb, self.width, self.height, self.fps, self.stop_event, self._publish)
                    return
                except Exception as exc:
                    if self._rgbd_started:
                        raise
                    fallback = f"深度不可用，已回退彩色：{exc}"
            if self.stop_event.is_set():
                return

            capture = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            capture.set(cv2.CAP_PROP_FPS, self.fps)
            if len(self.fourcc) == 4:
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))

            if not capture.isOpened():
                self.status.emit(f"无法打开摄像头 index={self.index}", True)
                return

            self.status.emit(fallback or f"摄像头 {self.index} · {self.width}×{self.height} @ {self.fps} fps",
                             bool(fallback))
            failures = 0
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    failures += 1
                    if failures == 1:
                        self.status.emit("取帧失败，正在重试…", True)
                    if failures >= 30:
                        break
                    time.sleep(0.05)
                    continue
                failures = 0
                self._publish(frame)
        except Exception as exc:
            self.status.emit(f"摄像头错误：{exc}", True)
        finally:
            if capture is not None:
                capture.release()
            self.finished.emit()
