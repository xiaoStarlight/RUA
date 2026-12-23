"""Persistent named six-servo poses."""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any


class PoseStore:
    def __init__(self, path: Path | None = None) -> None:
        config_home = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        self.path = path or config_home / "so_arm_viewer" / "poses.json"
        self._poses: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                for name, pose in payload.items():
                    if self._valid_pose(name, pose):
                        self._poses[name] = pose
        except (OSError, json.JSONDecodeError, TypeError):
            self._poses = {}

    @staticmethod
    def _valid_pose(name: Any, pose: Any) -> bool:
        if not isinstance(name, str) or not name or len(name) > 40 or "/" in name:
            return False
        if not isinstance(pose, dict) or not isinstance(pose.get("positions"), dict):
            return False
        if pose.get("name", name) != name:
            return False
        positions = pose["positions"]
        if set(positions) != {str(servo_id) for servo_id in range(1, 7)}:
            return False
        positions_valid = all(
            isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 4095
            for value in positions.values()
        )
        speed = pose.get("speed", 200)
        acceleration = pose.get("acceleration", 20)
        return (
            positions_valid
            and isinstance(speed, int)
            and not isinstance(speed, bool)
            and 1 <= speed <= 1000
            and isinstance(acceleration, int)
            and not isinstance(acceleration, bool)
            and 1 <= acceleration <= 100
        )

    def list(self) -> list[dict[str, Any]]:
        return [deepcopy(self._poses[name]) for name in sorted(self._poses)]

    def get(self, name: str) -> dict[str, Any] | None:
        pose = self._poses.get(name)
        return deepcopy(pose) if pose is not None else None

    @staticmethod
    def _clean_name(name: str) -> str:
        clean_name = name.strip()
        if not clean_name or len(clean_name) > 40 or "/" in clean_name:
            raise ValueError("位姿名称须为 1–40 个字符，且不能包含斜线")
        return clean_name

    def rename(self, name: str, new_name: str) -> dict[str, Any]:
        if name not in self._poses:
            raise ValueError("所选位姿不存在")
        new_name = self._clean_name(new_name)
        if new_name == name:
            return deepcopy(self._poses[name])
        if new_name in self._poses:
            raise ValueError(f"位姿“{new_name}”已存在，请使用其他名称")
        poses = self._poses.copy()
        poses[new_name] = {**poses.pop(name), "name": new_name}
        self._write(poses)
        return deepcopy(poses[new_name])

    def delete(self, name: str) -> None:
        if name not in self._poses:
            raise ValueError("所选位姿不存在")
        poses = self._poses.copy()
        del poses[name]
        self._write(poses)

    def save(
        self,
        name: str,
        positions: dict[int, int],
        speed: int,
        acceleration: int,
    ) -> dict[str, Any]:
        clean_name = self._clean_name(name)
        if any(isinstance(key, bool) or not isinstance(key, int) for key in positions):
            raise ValueError("舵机 ID 必须为整数")
        if set(positions) != set(range(1, 7)):
            raise ValueError("需要 ID 1–6 的完整位置")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 4095
            for value in positions.values()
        ):
            raise ValueError("舵机位置必须在 0–4095 范围内")
        normalized = {str(key): value for key, value in positions.items()}
        if (
            isinstance(speed, bool)
            or not isinstance(speed, int)
            or isinstance(acceleration, bool)
            or not isinstance(acceleration, int)
            or not 1 <= speed <= 1000
            or not 1 <= acceleration <= 100
        ):
            raise ValueError("运动速度或加速度参数超出范围")
        pose = {
            "name": clean_name,
            "positions": normalized,
            "speed": speed,
            "acceleration": acceleration,
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        self._write({**self._poses, clean_name: pose})
        return deepcopy(pose)

    def _write(self, poses: dict[str, dict[str, Any]]) -> None:
        # Publish changes in memory only after the file was replaced successfully.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix="poses-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(poses, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temp_name, self.path)
            self._poses = poses
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
