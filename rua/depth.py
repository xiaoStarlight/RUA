"""Optional RealSense RGB-D capture. No camera is opened at import time."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any


MAX_DEPTH_AGE = 1.0
NEAR_MM, FAR_MM = 250, 1000


def realsense_usb(index: int, root: Path = Path('/sys/class/video4linux')) -> Path | None:
    """Find the physical USB device, common to its color and depth video nodes."""
    node = root / f'video{index}'
    try:
        name = (node / 'name').read_text().lower()
        for parent in (node / 'device').resolve().parents:
            if (parent / 'idVendor').is_file():
                product = (parent / 'product').read_text().lower() if (parent / 'product').exists() else ''
                return parent if 'realsense' in name or 'realsense' in product else None
    except OSError:
        pass
    return None


def match_device(rs, context, usb: Path):
    # On a D455 the sysfs serial may be the ASIC serial, not the module serial
    # required by enable_device(). Never pick an arbitrary first camera.
    serial = (usb / 'serial').read_text().strip() if (usb / 'serial').exists() else ''
    for device in context.query_devices():
        info = rs.camera_info
        if device.supports(info.physical_port):
            path = Path(device.get_info(info.physical_port))
            if path.is_absolute() and usb in path.resolve().parents:
                return device
        for field in (info.serial_number, getattr(info, 'asic_serial_number', None)):
            if serial and field is not None and device.supports(field) and device.get_info(field) == serial:
                return device
    raise RuntimeError('未匹配到所选 USB 设备的 RealSense 深度流')


@dataclass(frozen=True)
class DepthFrame:
    """One owned, color-aligned Z16 sample; no buffers borrowed from the SDK."""

    raw: Any
    intrinsics: Any
    scale_mm: float
    model: str
    captured_at: float
    received: float

    @property
    def frame_id(self) -> str:
        return str(round(self.received * 1_000_000_000))

    def fresh(self) -> bool:
        return 0 <= time.monotonic() - self.received <= MAX_DEPTH_AGE

    def metadata(self) -> dict:
        k = self.intrinsics
        return {
            'device': self.model, 'frame_id': self.frame_id, 'captured_at': self.captured_at,
            'width': k.width, 'height': k.height, 'aligned_to': 'color', 'scale_mm': self.scale_mm,
            'intrinsics': {'fx': k.fx, 'fy': k.fy, 'cx': k.ppx, 'cy': k.ppy,
                           'model': str(k.model), 'coeffs': list(k.coeffs)},
        }

    def point(self, x: int, y: int) -> dict:
        """Pixel on the RGB grid -> approximate optical XYZ in mm, never fill holes."""
        if not (0 <= x < self.raw.shape[1] and 0 <= y < self.raw.shape[0]):
            raise ValueError('像素超出图像范围')
        value = int(self.raw[y, x])
        if value in (0, 65535):
            return {'valid': False, 'depth_mm': None, 'distance_mm': None, 'xyz_mm': None}
        import pyrealsense2 as rs

        z = value * self.scale_mm
        xyz = rs.rs2_deproject_pixel_to_point(self.intrinsics, [x, y], z / 1000)
        return {'valid': True, 'depth_mm': round(z, 3), 'distance_mm': round(math.hypot(*xyz) * 1000, 3),
                'xyz_mm': [round(v * 1000, 3) for v in xyz]}

    @cached_property
    def png(self) -> bytes:
        import cv2

        ok, data = cv2.imencode('.png', self.raw, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError('深度 PNG 编码失败')
        return data.tobytes()

    def colorize(self):
        """Fixed scale so a color does not change meaning as the arm moves."""
        import cv2
        import numpy as np

        intensity = (FAR_MM - self.raw.astype(np.float32) * self.scale_mm) * (255 / (FAR_MM - NEAR_MM))
        heat = cv2.applyColorMap(np.clip(intensity, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        heat[(self.raw == 0) | (self.raw == 65535)] = 0
        return heat


def capture_rgbd(usb: Path, width: int, height: int, fps: int, stop, publish) -> None:
    """Run inside the existing camera worker, with one pipeline for both streams."""
    import numpy as np
    import pyrealsense2 as rs

    context = rs.context()
    device = match_device(rs, context, usb)
    model = device.get_info(rs.camera_info.name)
    config = rs.config()
    config.enable_device(device.get_info(rs.camera_info.serial_number))
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, rs.format.z16, fps)
    pipeline = rs.pipeline(context)
    if stop.is_set():
        return
    profile = pipeline.start(config)
    try:
        scale_mm = profile.get_device().first_depth_sensor().get_depth_scale() * 1000
        align = rs.align(rs.stream.color)
        intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        last_pair = time.monotonic()
        while not stop.is_set():
            ok, frames = pipeline.try_wait_for_frames(300)
            if stop.is_set():
                break
            now = time.monotonic()
            captured_at = time.time()
            if now - last_pair > 3:
                raise RuntimeError('同步彩色和深度帧超时')
            if not ok:
                continue
            pair = align.process(frames)
            color, depth = pair.get_color_frame(), pair.get_depth_frame()
            if not color or not depth:
                continue
            raw = np.asanyarray(depth.get_data()).copy()
            raw.flags.writeable = False
            if raw.shape != (height, width) or raw.dtype != np.uint16:
                raise RuntimeError('深度图格式或对齐尺寸不符')
            last_pair = now
            publish(np.asanyarray(color.get_data()),
                    DepthFrame(raw, intrinsics, scale_mm, model, captured_at, now))
    finally:
        pipeline.stop()
