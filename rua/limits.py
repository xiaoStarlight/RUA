"""Persistent per-servo command limits."""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any


class ServoLimitStore:
    def __init__(self, path: Path | None = None) -> None:
        config_home = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        self.path = path or config_home / "so_arm_viewer" / "limits.json"
        self._limits = {
            servo_id: {"min": 0, "max": 4095, "configured": False}
            for servo_id in range(1, 7)
        }
        self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return
            for servo_id in range(1, 7):
                item = payload.get(str(servo_id), {})
                if not isinstance(item, dict):
                    continue
                minimum, maximum = item.get("min"), item.get("max")
                configured = item.get("configured", False)
                if (
                    isinstance(minimum, int)
                    and not isinstance(minimum, bool)
                    and isinstance(maximum, int)
                    and not isinstance(maximum, bool)
                    and 0 <= minimum < maximum <= 4095
                    and isinstance(configured, bool)
                ):
                    self._limits[servo_id] = {
                        "min": minimum,
                        "max": maximum,
                        "configured": configured,
                    }
        except (OSError, json.JSONDecodeError, TypeError):
            return

    def get(self, servo_id: int) -> dict[str, Any]:
        return deepcopy(self._limits[servo_id])

    def all(self) -> dict[int, dict[str, Any]]:
        return deepcopy(self._limits)

    def set(self, servo_id: int, minimum: int, maximum: int) -> dict[str, Any]:
        if servo_id not in range(1, 7):
            raise ValueError("舵机 ID 必须在 1–6 范围内")
        if (
            isinstance(minimum, bool)
            or not isinstance(minimum, int)
            or isinstance(maximum, bool)
            or not isinstance(maximum, int)
            or not 0 <= minimum < maximum <= 4095
        ):
            raise ValueError("限位必须满足 0 ≤ 最小值 < 最大值 ≤ 4095")
        self._limits[servo_id] = {"min": minimum, "max": maximum, "configured": True}
        self._write()
        return self.get(servo_id)

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix="limits-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(
                    {str(key): value for key, value in self._limits.items()},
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
