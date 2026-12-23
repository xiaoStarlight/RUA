"""Saved single-joint identification experiments."""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any


class JointTestStore:
    def __init__(self, path: Path | None = None) -> None:
        config_home = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        self.path = path or config_home / "so_arm_viewer" / "joint_tests.json"
        self._tests: dict[int, dict[str, Any]] = {}
        self._load()

    @staticmethod
    def _valid_test(servo_id: int, test: Any) -> bool:
        if not isinstance(test, dict) or test.get("servo_id", servo_id) != servo_id:
            return False
        baseline = test.get("baseline_positions")
        if not isinstance(baseline, dict) or set(baseline) != {str(i) for i in range(1, 7)}:
            return False
        if not all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and 0 <= value <= 4095
            for value in baseline.values()
        ):
            return False
        target = test.get("test_position")
        speed = test.get("speed", 200)
        acceleration = test.get("acceleration", 20)
        note = test.get("function_note", "")
        return (
            isinstance(target, int)
            and not isinstance(target, bool)
            and 0 <= target <= 4095
            and isinstance(speed, int)
            and not isinstance(speed, bool)
            and 1 <= speed <= 1000
            and isinstance(acceleration, int)
            and not isinstance(acceleration, bool)
            and 1 <= acceleration <= 100
            and isinstance(note, str)
            and len(note) <= 160
        )

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return
            for raw_id, test in payload.items():
                try:
                    servo_id = int(raw_id)
                except (TypeError, ValueError):
                    continue
                if servo_id in range(1, 7) and self._valid_test(servo_id, test):
                    self._tests[servo_id] = test
        except (OSError, json.JSONDecodeError, TypeError):
            return

    def get(self, servo_id: int) -> dict[str, Any] | None:
        test = self._tests.get(servo_id)
        return deepcopy(test) if test is not None else None

    def list(self) -> list[dict[str, Any]]:
        return [deepcopy(self._tests[key]) for key in sorted(self._tests)]

    def save(
        self,
        servo_id: int,
        baseline_positions: dict[int, int],
        test_position: int,
        speed: int,
        acceleration: int,
        function_note: str = "",
    ) -> dict[str, Any]:
        if servo_id not in range(1, 7):
            raise ValueError("舵机 ID 必须在 1–6 范围内")
        if set(baseline_positions) != set(range(1, 7)):
            raise ValueError("需要六个舵机的完整基准位姿")
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= 4095
            for value in baseline_positions.values()
        ):
            raise ValueError("基准位置必须在 0–4095 范围内")
        if (
            isinstance(test_position, bool)
            or not isinstance(test_position, int)
            or not 0 <= test_position <= 4095
        ):
            raise ValueError("试动位置必须在 0–4095 范围内")
        if not 1 <= speed <= 1000 or not 1 <= acceleration <= 100:
            raise ValueError("运动速度或加速度参数超出范围")
        note = function_note.strip()
        if len(note) > 160:
            raise ValueError("功能备注最多 160 个字符")
        profile = {
            "servo_id": servo_id,
            "baseline_positions": {
                str(key): value for key, value in baseline_positions.items()
            },
            "test_position": test_position,
            "speed": speed,
            "acceleration": acceleration,
            "function_note": note,
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        self._tests[servo_id] = profile
        self._write()
        return deepcopy(profile)

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix="joint-tests-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(
                    {str(key): value for key, value in self._tests.items()},
                    handle,
                    ensure_ascii=False,
                    indent=2,
                )
                handle.write("\n")
            os.replace(temp_name, self.path)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
