"""Opt-in, localhost-only API for AI tools to observe and command the arm."""

from __future__ import annotations

import json
import secrets
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future, TimeoutError
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from PySide6.QtCore import QObject, Signal

from so_arm_depth import DepthFrame


# Coarse pose comparison in encoder counts. Never used for register verification,
# commanded limits, or as proof of contact/clearance at the gripper.
POSE_TOLERANCE_RAW = 30
MAX_SAMPLE_GAP = 1.5


class DashboardState:
    """Thread-safe snapshot of the GUI's current robot and camera data."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._servo_connection = {
            "connected": False,
            "port": None,
            "message": "未连接",
            "updated_at": None,
        }
        self._servos: dict[int, dict[str, Any]] = {}
        self._servo_sample_at: float | None = None
        self._sample_time: float | None = None
        self._drives: dict[int, dict] = {}
        self._previous_near: dict[int, int] = {}
        self._poses: list[dict[str, Any]] = []
        self._servo_limits = {
            servo_id: {"min": 0, "max": 4095, "configured": False}
            for servo_id in range(1, 7)
        }
        self._joint_tests: dict[int, dict[str, Any]] = {}
        self._torque_hold = {"enabled": False, "message": "尚未启用"}
        self._cameras: dict[str, dict[str, Any]] = {
            "front": self._new_camera(0, "MJPG"),
            "side": self._new_camera(6, "YUYV"),
        }
        # API JPEGs are published at most 5 times/s. Keep their matching depth
        # samples briefly so callers can name the frame they actually inspected.
        self._depth_frames: dict[str, deque[DepthFrame]] = {
            name: deque(maxlen=6) for name in self._cameras
        }

    @staticmethod
    def _new_camera(index: int, fourcc: str) -> dict[str, Any]:
        return {
            "running": False,
            "index": index,
            "width": 640,
            "height": 480,
            "fps": 30,
            "fourcc": fourcc,
            "message": "未启动",
            "last_frame_at": None,
            "jpeg": None,
        }

    def set_servo_connection(self, connected: bool, port: str | None, message: str) -> None:
        with self._lock:
            self._servo_connection = {
                "connected": connected,
                "port": port if connected else None,
                "message": message,
                "updated_at": time.time(),
            }
            if not connected:
                self._servos = {}
                self._servo_sample_at = None
                self._sample_time = None
                self.clear_drive_checks()
                self._torque_hold = {"enabled": False, "message": "串口断开，保持状态未知"}

    def clear_drive_checks(self) -> None:
        with self._lock:
            self._drives.clear()
            self._previous_near.clear()

    def set_drive_check(self, sid: int, target: int, writes: int, confirmed: bool) -> None:
        with self._lock:
            # Even a repeated target needs two new samples after its own check.
            self._previous_near.pop(sid, None)
            self._drives[sid] = {"target_raw": target, "write_count": writes, "confirmed": confirmed,
                                 "error_raw": None, "settled": False}

    def _sample_fresh(self) -> bool:
        return self._sample_time is not None and 0 <= time.monotonic() - self._sample_time <= MAX_SAMPLE_GAP

    def _update_drive_feedback(self, sampled_at: float) -> None:
        # Called once per hardware sample, never by GET /status or the slider timer.
        if not self._sample_fresh() or sampled_at <= self._sample_time:
            self._previous_near.clear()
        self._sample_time = sampled_at
        fresh = self._sample_fresh()
        for sid, drive in self._drives.items():
            values = self._servos.get(sid, {})
            position = values.get("position")
            target = drive["target_raw"]
            if values.get("fault"):
                drive["confirmed"] = False
            drive["error_raw"] = position - target if position is not None else None
            previous = self._previous_near.pop(sid, None)
            drive["settled"] = False
            if (not fresh or not drive["confirmed"] or position is None or values.get("error")
                    or values.get("moving") != 0 or values.get("speed") != 0
                    or abs(position - target) > POSE_TOLERANCE_RAW
                    or not self.single_position_allowed(sid, position)
                    or not self.single_position_allowed(sid, target)):
                continue
            self._previous_near[sid] = position
            drive["settled"] = previous is not None and abs(position - previous) <= 2

    def set_servo_snapshot(self, snapshot: dict[int, dict[str, Any]], sampled_at: float | None = None) -> None:
        with self._lock:
            if sampled_at is None:
                sampled_at = time.monotonic()
            self._servos = deepcopy(snapshot)
            self._servo_sample_at = time.time() - (time.monotonic() - sampled_at)
            self._update_drive_feedback(sampled_at)
            for servo_id, profile in self._joint_tests.items():
                if profile.get("phase") != "restoring":
                    continue
                baseline = profile["baseline_positions"]
                if all(self._drives.get(i, {}).get("settled") and
                       self._drives[i]["target_raw"] == baseline[str(i)] for i in range(1, 7)):
                    profile["phase"] = "baseline_restored"
                    profile["phase_message"] = f"六舵机已在基准位姿 ±{POSE_TOLERANCE_RAW} 计数内停稳。"

    def set_poses(self, poses: list[dict[str, Any]]) -> None:
        with self._lock:
            self._poses = deepcopy(poses)

    def set_servo_limits(self, limits: dict[int, dict[str, Any]]) -> None:
        with self._lock:
            for sid, limit in limits.items():
                if self._servo_limits.get(sid) != limit:
                    self._drives.pop(sid, None)
                    self._previous_near.pop(sid, None)
            self._servo_limits = deepcopy(limits)

    def set_torque_hold(self, enabled: bool, message: str) -> None:
        with self._lock:
            self._torque_hold = {"enabled": enabled, "message": message}

    def servo_limit(self, servo_id: int) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self._servo_limits[servo_id])

    def all_limits_configured(self) -> bool:
        with self._lock:
            return all(self._servo_limits[i].get("configured") for i in range(1, 7))

    def position_allowed(self, servo_id: int, position: int) -> bool:
        with self._lock:
            limit = self._servo_limits[servo_id]
            return bool(
                limit.get("configured")
                and limit["min"] <= position <= limit["max"]
            )

    def single_position_allowed(self, servo_id: int, position: int) -> bool:
        with self._lock:
            limit = self._servo_limits[servo_id]
            if servo_id == 1 and not limit.get("configured"):
                return 0 <= position <= 4095
            return bool(limit.get("configured") and limit["min"] <= position <= limit["max"])

    def servo_is_reporting(self, servo_id: int) -> bool:
        with self._lock:
            return bool(self._servo_connection["connected"]) and (
                (self._servos.get(servo_id) or {}).get("position") is not None
            )

    def set_joint_test_profiles(self, profiles: list[dict[str, Any]]) -> None:
        with self._lock:
            self._joint_tests = {
                int(profile["servo_id"]): {
                    **deepcopy(profile),
                    "phase": "ready",
                    "phase_message": "配置已保存，可开始单舵机试动。",
                }
                for profile in profiles
            }

    def upsert_joint_test_profile(self, profile: dict[str, Any]) -> None:
        servo_id = int(profile["servo_id"])
        with self._lock:
            self._joint_tests[servo_id] = {
                **deepcopy(profile),
                "phase": "ready",
                "phase_message": "配置已保存，可开始单舵机试动。",
            }

    def joint_test(self, servo_id: int) -> dict[str, Any] | None:
        with self._lock:
            profile = self._joint_tests.get(servo_id)
            return deepcopy(profile) if profile is not None else None

    def set_joint_test_phase(self, servo_id: int, phase: str, message: str) -> None:
        with self._lock:
            if servo_id in self._joint_tests:
                self._joint_tests[servo_id]["phase"] = phase
                self._joint_tests[servo_id]["phase_message"] = message

    @staticmethod
    def _api_servo_values(values: dict[str, Any]) -> dict[str, Any]:
        voltage = values.get("voltage")
        current = values.get("current")
        return {
            "position_raw": values.get("position"),
            "speed_raw": values.get("speed"),
            "load_raw": values.get("load"),
            "voltage_v": voltage / 10.0 if voltage is not None else None,
            "temperature_c": values.get("temperature"),
            "current_ma": current * 6.5 if current is not None else None,
            "moving": values.get("moving"),
            "error": values.get("error"),
        }

    def set_camera_status(
        self,
        name: str,
        running: bool,
        index: int,
        fourcc: str,
        message: str,
    ) -> None:
        with self._lock:
            camera = self._cameras[name]
            camera.update(
                running=running,
                index=index,
                width=640,
                height=480,
                fps=30,
                fourcc=fourcc,
                message=message,
            )
            if not running:
                camera["jpeg"] = None
                camera["last_frame_at"] = None
                self._depth_frames[name].clear()

    def set_camera_frame(self, name: str, jpeg: bytes, depth: DepthFrame | None = None) -> None:
        if not jpeg:
            return
        with self._lock:
            camera = self._cameras[name]
            if not camera["running"]:
                return
            camera["jpeg"] = jpeg
            camera["last_frame_at"] = depth.captured_at if depth is not None else time.time()
            if depth is not None:
                self._depth_frames[name].append(depth)
            else:
                self._depth_frames[name].clear()

    def camera_sample(self, name: str) -> tuple[bytes | None, float | None, DepthFrame | None]:
        with self._lock:
            camera = self._cameras[name]
            history = self._depth_frames[name]
            return camera["jpeg"], camera["last_frame_at"], history[-1] if history else None

    def depth_frame(self, name: str, frame_id: str | None = None) -> DepthFrame | None:
        with self._lock:
            for frame in reversed(self._depth_frames[name]):
                if frame_id is None or frame_id == frame.frame_id:
                    return frame if frame.fresh() else None
            return None

    def status(self) -> dict[str, Any]:
        with self._lock:
            cameras = {}
            for name, camera in self._cameras.items():
                cameras[name] = {key: value for key, value in camera.items() if key != "jpeg"}
                depth = self.depth_frame(name)
                cameras[name]["depth"] = depth.metadata() if depth is not None else None
            fresh = self._sample_fresh()
            servos = {}
            for sid, values in self._servos.items():
                servo = self._api_servo_values(values)
                drive = self._drives.get(sid)
                servo["drive"] = ({**drive, "settled": fresh and drive["settled"]}
                                  if drive is not None else None)
                servos[str(sid)] = servo
            return {
                "servo_bus": deepcopy(self._servo_connection),
                "torque_hold": deepcopy(self._torque_hold),
                "servo_sample_at": self._servo_sample_at,
                "servo_sample_fresh": fresh,
                "pose_tolerance_raw": POSE_TOLERANCE_RAW,
                "servo_joint_names": {
                    "1": "gripper",
                    "2": "wrist_roll",
                    "3": "wrist_flex",
                    "4": "elbow_flex",
                    "5": "shoulder_lift",
                    "6": "shoulder_pan",
                },
                "servo_joint_labels_zh": {
                    "1": "夹爪",
                    "2": "腕部旋转",
                    "3": "腕部俯仰",
                    "4": "肘部",
                    "5": "肩部俯仰",
                    "6": "肩部旋转",
                },
                "servos": servos,
                "saved_poses": deepcopy(self._poses),
                "servo_limits": {
                    str(key): deepcopy(value) for key, value in self._servo_limits.items()
                },
                "joint_tests": {
                    str(key): deepcopy(value) for key, value in self._joint_tests.items()
                },
                "cameras": deepcopy(cameras),
            }

    def is_servo_connected(self) -> bool:
        with self._lock:
            return bool(self._servo_connection["connected"])

    def all_servos_reporting(self) -> bool:
        with self._lock:
            return bool(self._servo_connection["connected"]) and all(
                (self._servos.get(servo_id) or {}).get("position") is not None
                for servo_id in range(1, 7)
            )

    def all_servos_stopped(self) -> bool:
        with self._lock:
            return bool(self._servo_connection["connected"]) and all(
                (self._servos.get(servo_id) or {}).get("moving") == 0
                for servo_id in range(1, 7)
            )

    def camera_frame(self, name: str) -> tuple[bytes | None, float | None]:
        jpeg, timestamp, _ = self.camera_sample(name)
        return jpeg, timestamp


class LocalAPIBridge(QObject):
    """Dispatch API move requests through the same serial worker as the GUI."""

    move_requested = Signal(int, int, int, int, str)
    pose_move_requested = Signal(object, int, int, str)
    hold_requested = Signal(str)

    def __init__(self, state: DashboardState, servo_worker: QObject) -> None:
        super().__init__()
        self.state = state
        self._pending: dict[str, Future] = {}
        self._lock = threading.RLock()
        self._session: object | None = None
        self.move_requested.connect(servo_worker.move_servo)
        self.pose_move_requested.connect(servo_worker.move_pose)
        self.hold_requested.connect(servo_worker.enable_all_hold)
        servo_worker.command_completed.connect(self._complete_move)

    def set_session(self, session: object | None) -> None:
        # A handler can still be reading its request when the user presses stop.
        # Its original session must stay invalid even after a fresh API start.
        with self._lock:
            self._session = session
            pending, self._pending = self._pending, {}
        for future in pending.values():
            future.set_result((False, "AI 控制已关闭。"))

    def _dispatch(self, session, signal, *args) -> tuple[bool, str]:
        request_id = "api:" + uuid.uuid4().hex
        future: Future = Future()
        with self._lock:
            if self._session is None or (session is not None and session is not self._session):
                return False, "AI 控制已关闭。"
            if not self.state.is_servo_connected():
                return False, "舵机串口未连接"
            self._pending[request_id] = future
            signal.emit(*args, request_id)
        try:
            return future.result(timeout=8)
        except TimeoutError:
            return False, "等待舵机命令结果超时"
        finally:
            with self._lock:
                self._pending.pop(request_id, None)

    def move_servo(self, servo_id: int, position: int, speed: int, acceleration: int,
                   *, session=None) -> tuple[bool, str]:
        return self._dispatch(session, self.move_requested, servo_id, position, speed, acceleration)

    def move_pose(self, positions: dict[int, int], speed: int, acceleration: int,
                  *, session=None) -> tuple[bool, str]:
        return self._dispatch(session, self.pose_move_requested, positions, speed, acceleration)

    def enable_all_hold(self, *, session=None) -> tuple[bool, str]:
        return self._dispatch(session, self.hold_requested)

    def _complete_move(self, request_id: str, success: bool, message: str) -> None:
        if not request_id:
            return
        with self._lock:
            future = self._pending.pop(request_id, None)
        if future is not None and not future.done():
            future.set_result((success, message))


class JointTestActions:
    """Validate and perform a configured one-joint test/restore sequence."""

    def __init__(self, state: DashboardState, bridge: LocalAPIBridge) -> None:
        self.state = state
        self.bridge = bridge
        self._lock = threading.Lock()

    def _profile_and_baseline(
        self, servo_id: int
    ) -> tuple[dict[str, Any] | None, dict[int, int] | None, str]:
        profile = self.state.joint_test(servo_id)
        if profile is None:
            return None, None, f"舵机 ID {servo_id} 尚未保存试动配置。"
        if not self.state.is_servo_connected():
            return None, None, "舵机串口未连接。"
        baseline = {int(key): int(value) for key, value in profile["baseline_positions"].items()}
        for joint_id, value in baseline.items():
            if not self.state.position_allowed(joint_id, value):
                return None, None, f"舵机 ID {joint_id} 的基准位置超出已配置限位。"
        return profile, baseline, ""

    def run(self, servo_id: int, *, session=None) -> tuple[bool, str]:
        with self._lock:
            return self._run_locked(servo_id, session)

    def _run_locked(self, servo_id: int, session) -> tuple[bool, str]:
        profile, baseline, error = self._profile_and_baseline(servo_id)
        if error:
            return False, error
        assert profile is not None and baseline is not None
        if profile.get("phase", "ready") not in ("ready", "baseline_restored"):
            return False, "上一次单舵机试动尚未恢复基准位姿。"
        if not self.state.all_servos_reporting():
            return False, "安全试动需要六个舵机都有有效位置反馈；可用六舵机位姿滑块手动发送目标。"
        if not self.state.all_servos_stopped():
            return False, "请等待六个舵机停止后再开始试动。"
        status = self.state.status()
        for joint_id, expected in baseline.items():
            current = status["servos"].get(str(joint_id), {}).get("position_raw")
            if current is None or abs(current - expected) > POSE_TOLERANCE_RAW:
                delta = abs(current - expected) if current is not None else "未知"
                return False, (
                    f"机械臂当前与保存的基准位姿不同（ID {joint_id} 差 {delta}），"
                    "请先恢复基准或重新记录。"
                )
        test_position = profile["test_position"]
        if test_position == baseline[servo_id]:
            return False, "试动目标与基准位置相同，请先设置另一个值。"
        if not self.state.position_allowed(servo_id, test_position):
            return False, f"ID {servo_id} 的试动目标超出已配置限位。"
        self.state.set_joint_test_phase(servo_id, "moving_to_test", "正在移动选定舵机到试动目标。")
        success, message = self.bridge.move_servo(
            servo_id,
            test_position,
            profile.get("speed", 200),
            profile.get("acceleration", 20),
            session=session,
        )
        self.state.set_joint_test_phase(
            servo_id,
            "observing" if success else "ready",
            "试动目标已发送，可观察相机画面并确认关节作用。" if success else message,
        )
        return success, message

    def restore(self, servo_id: int, *, session=None) -> tuple[bool, str]:
        with self._lock:
            return self._restore_locked(servo_id, session)

    def _restore_locked(self, servo_id: int, session) -> tuple[bool, str]:
        profile, baseline, error = self._profile_and_baseline(servo_id)
        if error:
            return False, error
        assert profile is not None and baseline is not None
        self.state.set_joint_test_phase(servo_id, "restoring", "正在同步恢复六舵机基准位姿。")
        success, message = self.bridge.move_pose(
            baseline,
            profile.get("speed", 200),
            profile.get("acceleration", 20),
            session=session,
        )
        if not success:
            self.state.set_joint_test_phase(servo_id, "observing", message)
        return success, message


class LocalAPIServer:
    """Small authenticated HTTP API bound exclusively to loopback."""

    def __init__(
        self,
        state: DashboardState,
        bridge: LocalAPIBridge,
        joint_test_actions: JointTestActions,
    ) -> None:
        self.state = state
        self.bridge = bridge
        self.joint_test_actions = joint_test_actions
        self.token: str | None = None
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._server is not None

    @property
    def port(self) -> int | None:
        if self._server is None:
            return None
        return int(self._server.server_address[1])

    def start(self, port: int = 8765) -> str:
        if self.running:
            raise RuntimeError("本地 AI 接口已经启动")
        token = secrets.token_urlsafe(24)
        session = object()
        api = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "SOArmLocalAPI/1.0"

            def log_message(self, _format: str, *args: Any) -> None:
                return

            def _authorized(self) -> bool:
                supplied = self.headers.get("Authorization", "")
                if api.token is token and secrets.compare_digest(supplied, f"Bearer {token}"):
                    return True
                self._send_json(401, {"error": "unauthorized", "message": "需要有效的 Bearer API 密钥"})
                return False

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _camera_get(self, name: str, resource: str) -> None:
                if name not in ("front", "side"):
                    self._send_json(404, {"error": "unknown_camera"})
                    return
                if resource == "frame.jpg":
                    data, timestamp, depth = api.state.camera_sample(name)
                    if not data or (depth is not None and not depth.fresh()):
                        self._send_json(503, {"error": "camera_not_ready", "camera": name})
                        return
                    content_type = "image/jpeg"
                elif resource in ("depth.png", "point"):
                    try:
                        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True, max_num_fields=3)
                        if any(len(v) != 1 for v in query.values()):
                            raise ValueError("参数不可重复")
                        frame_id = query.get("frame_id", [None])[0]
                        if frame_id is not None and not frame_id.isdecimal():
                            raise ValueError("无效帧号")
                        depth = api.state.depth_frame(name, frame_id)
                        if depth is None:
                            if frame_id is not None:
                                self._send_json(409, {"error": "frame_unavailable", "camera": name})
                            else:
                                self._send_json(503, {"error": "depth_not_ready", "camera": name})
                            return
                        if resource == "point":
                            if not ("x" in query and "y" in query):
                                raise ValueError("需要整数像素坐标 x 和 y")
                            x, y = int(query["x"][0]), int(query["y"][0])
                            point = depth.point(x, y)
                            self._send_json(200, {"camera": name, "frame_id": depth.frame_id,
                                                  "captured_at": depth.captured_at, "x": x, "y": y,
                                                  "coordinate_frame": "color_optical", **point})
                            return
                    except ValueError as exc:
                        self._send_json(400, {"error": "invalid_request", "message": str(exc)})
                        return
                    data, timestamp = depth.png, depth.captured_at
                    content_type = "image/png"
                else:
                    self._send_json(404, {"error": "not_found"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                if timestamp is not None:
                    self.send_header("X-Frame-Timestamp", str(timestamp))
                if depth is not None:
                    self.send_header("X-Frame-Id", depth.frame_id)
                    self.send_header("X-Depth-Scale-Mm", str(depth.scale_mm))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
                if not self._authorized():
                    return
                path = urlsplit(self.path).path
                if path == "/api/v1/status":
                    self._send_json(200, {"ok": True, **api.state.status()})
                    return
                if path == "/api/v1/poses":
                    self._send_json(200, {"poses": api.state.status()["saved_poses"]})
                    return
                if path == "/api/v1/joint-tests":
                    self._send_json(200, {"joint_tests": api.state.status()["joint_tests"]})
                    return
                if path == "/api/v1":
                    self._send_json(
                        200,
                        {
                            "name": "SO-ARM101 Local AI API",
                            "version": "1.0",
                            "bind": "127.0.0.1",
                            "authentication": "Authorization: Bearer <token>",
                            "endpoints": [
                                "GET /api/v1/status",
                                "GET /api/v1/poses",
                                "GET /api/v1/joint-tests",
                                "GET /api/v1/cameras/front/frame.jpg",
                                "GET /api/v1/cameras/side/frame.jpg",
                                "GET /api/v1/cameras/{front|side}/depth.png?frame_id=...",
                                "GET /api/v1/cameras/{front|side}/point?x=...&y=...&frame_id=...",
                                "POST /api/v1/hold  enable all six servos at their measured positions",
                                "POST /api/v1/pose/move  {positions: {1..6}, speed?, acceleration?}",
                                "POST /api/v1/servo/{id}/move  {position, speed?, acceleration?}",
                                "POST /api/v1/poses/{name}/recall  {speed?, acceleration?}",
                                "POST /api/v1/joint-tests/{id}/run",
                                "POST /api/v1/joint-tests/{id}/restore",
                            ],
                        },
                    )
                    return
                prefix = "/api/v1/cameras/"
                if path.startswith(prefix):
                    camera_name, _, resource = path[len(prefix):].partition("/")
                    self._camera_get(camera_name, resource)
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
                if not self._authorized():
                    return
                path = urlsplit(self.path).path
                parts = path.strip("/").split("/")
                if path == "/api/v1/hold":
                    success, message = api.bridge.enable_all_hold(session=session)
                    self._send_json(200 if success else 409, {
                        "ok": success,
                        "torque_hold": success,
                        "message": message,
                    })
                    return
                if path == "/api/v1/pose/move":
                    if not api.state.is_servo_connected():
                        self._send_json(409, {"error": "servo_not_connected"})
                        return
                    if not api.state.all_limits_configured():
                        self._send_json(409, {"error": "servo_limits_not_configured"})
                        return
                    try:
                        content_length = int(self.headers.get("Content-Length", "0"))
                        if content_length <= 0 or content_length > 4096:
                            raise ValueError("request body must be between 1 and 4096 bytes")
                        payload = json.loads(self.rfile.read(content_length))
                        if not isinstance(payload, dict) or not isinstance(payload.get("positions"), dict):
                            raise ValueError("positions must be an object containing IDs 1–6")
                        raw_positions = payload["positions"]
                        if set(raw_positions) != {str(i) for i in range(1, 7)}:
                            raise ValueError("positions must contain exactly servo IDs 1–6")
                        positions = {}
                        for raw_id, value in raw_positions.items():
                            servo_id = int(raw_id)
                            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 4095:
                                raise ValueError(f"servo ID {servo_id} position must be 0–4095")
                            if not api.state.position_allowed(servo_id, value):
                                raise ValueError(f"servo ID {servo_id} target is outside its configured limit")
                            positions[servo_id] = value
                        speed = payload.get("speed", 200)
                        acceleration = payload.get("acceleration", 20)
                        if isinstance(speed, bool) or not isinstance(speed, int) or not 1 <= speed <= 1000:
                            raise ValueError("speed must be an integer from 1 to 1000")
                        if isinstance(acceleration, bool) or not isinstance(acceleration, int) or not 1 <= acceleration <= 100:
                            raise ValueError("acceleration must be an integer from 1 to 100")
                    except (ValueError, TypeError, json.JSONDecodeError) as exc:
                        self._send_json(400, {"error": "invalid_request", "message": str(exc)})
                        return
                    success, message = api.bridge.move_pose(positions, speed, acceleration, session=session)
                    self._send_json(200 if success else 502, {
                        "ok": success,
                        "positions": {str(key): value for key, value in positions.items()},
                        "speed": speed,
                        "acceleration": acceleration,
                        "message": message,
                    })
                    return
                if len(parts) == 5 and parts[:3] == ["api", "v1", "joint-tests"]:
                    try:
                        servo_id = int(parts[3])
                    except ValueError:
                        self._send_json(400, {"error": "invalid_servo_id"})
                        return
                    if servo_id not in range(1, 7):
                        self._send_json(400, {"error": "servo_id_out_of_range"})
                        return
                    if parts[4] not in ("run", "restore"):
                        self._send_json(404, {"error": "not_found"})
                        return
                    if parts[4] == "run":
                        success, message = api.joint_test_actions.run(servo_id, session=session)
                    else:
                        success, message = api.joint_test_actions.restore(servo_id, session=session)
                    profile = api.state.joint_test(servo_id)
                    self._send_json(200 if success else 409, {
                        "ok": success,
                        "servo_id": servo_id,
                        "action": parts[4],
                        "profile": profile,
                        "message": message,
                    })
                    return
                if len(parts) == 5 and parts[:3] == ["api", "v1", "poses"] and parts[4] == "recall":
                    pose_name = unquote(parts[3])
                    status = api.state.status()
                    pose = next(
                        (item for item in status["saved_poses"] if item.get("name") == pose_name),
                        None,
                    )
                    if pose is None:
                        self._send_json(404, {"error": "pose_not_found", "name": pose_name})
                        return
                    if not api.state.is_servo_connected():
                        self._send_json(409, {"error": "servo_not_connected"})
                        return
                    if not api.state.all_limits_configured():
                        self._send_json(409, {"error": "servo_limits_not_configured"})
                        return
                    try:
                        content_length = int(self.headers.get("Content-Length", "0"))
                        if content_length < 0 or content_length > 4096:
                            raise ValueError("request body must not exceed 4096 bytes")
                        payload = json.loads(self.rfile.read(content_length)) if content_length else {}
                        if not isinstance(payload, dict):
                            raise ValueError("JSON body must be an object")
                        speed = payload.get("speed", pose.get("speed", 200))
                        acceleration = payload.get("acceleration", pose.get("acceleration", 20))
                        if isinstance(speed, bool) or not isinstance(speed, int) or not 1 <= speed <= 1000:
                            raise ValueError("speed must be an integer from 1 to 1000")
                        if isinstance(acceleration, bool) or not isinstance(acceleration, int) or not 1 <= acceleration <= 100:
                            raise ValueError("acceleration must be an integer from 1 to 100")
                        positions = {
                            int(key): value for key, value in pose["positions"].items()
                        }
                        if any(
                            not api.state.position_allowed(joint_id, position)
                            for joint_id, position in positions.items()
                        ):
                            raise ValueError("saved pose contains a target outside the configured servo limits")
                    except (ValueError, TypeError, json.JSONDecodeError) as exc:
                        self._send_json(400, {"error": "invalid_request", "message": str(exc)})
                        return
                    success, message = api.bridge.move_pose(positions, speed, acceleration, session=session)
                    self._send_json(200 if success else 502, {
                        "ok": success,
                        "pose": pose_name,
                        "positions": pose["positions"],
                        "speed": speed,
                        "acceleration": acceleration,
                        "message": message,
                    })
                    return
                if len(parts) != 5 or parts[:3] != ["api", "v1", "servo"] or parts[4] != "move":
                    self._send_json(404, {"error": "not_found"})
                    return
                try:
                    servo_id = int(parts[3])
                except ValueError:
                    self._send_json(400, {"error": "invalid_servo_id"})
                    return
                if servo_id < 1 or servo_id > 6:
                    self._send_json(400, {"error": "servo_id_out_of_range", "valid_ids": [1, 2, 3, 4, 5, 6]})
                    return
                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                    if content_length <= 0 or content_length > 4096:
                        raise ValueError("request body must be between 1 and 4096 bytes")
                    payload = json.loads(self.rfile.read(content_length))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON body must be an object")
                    position = payload.get("position")
                    speed = payload.get("speed", 200)
                    acceleration = payload.get("acceleration", 20)
                    if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position <= 4095:
                        raise ValueError("position must be an integer from 0 to 4095")
                    if isinstance(speed, bool) or not isinstance(speed, int) or not 1 <= speed <= 1000:
                        raise ValueError("speed must be an integer from 1 to 1000")
                    if isinstance(acceleration, bool) or not isinstance(acceleration, int) or not 1 <= acceleration <= 100:
                        raise ValueError("acceleration must be an integer from 1 to 100")
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": "invalid_request", "message": str(exc)})
                    return
                if not api.state.is_servo_connected():
                    self._send_json(409, {"error": "servo_not_connected"})
                    return
                limit = api.state.servo_limit(servo_id)
                if not limit.get("configured") and servo_id != 1:
                    self._send_json(409, {"error": "servo_limit_not_configured", "servo_id": servo_id})
                    return
                if limit.get("configured") and not limit["min"] <= position <= limit["max"]:
                    self._send_json(400, {
                        "error": "target_outside_servo_limits",
                        "servo_id": servo_id,
                        "limit": limit,
                    })
                    return
                success, message = api.bridge.move_servo(servo_id, position, speed, acceleration, session=session)
                self._send_json(200 if success else 502, {
                    "ok": success,
                    "servo_id": servo_id,
                    "position": position,
                    "speed": speed,
                    "acceleration": acceleration,
                    "message": message,
                })

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.token = token
        self.bridge.set_session(session)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.05,),
                                        name="so-arm-local-api", daemon=True)
        self._thread.start()
        return token

    def stop(self) -> None:
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        self.token = None
        self.bridge.set_session(None)
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=2)
