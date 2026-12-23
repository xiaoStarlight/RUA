"""RGB-D regression tests with synthetic frames, no camera or servo connection."""

import json
import os
import time
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from so_arm_api import DashboardState, LocalAPIServer
from so_arm_depth import DepthFrame, MAX_DEPTH_AGE, match_device, realsense_usb
from so_arm_hardware import CameraWorker
from so_arm_viewer import CameraPanel

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None


class DeviceTests(unittest.TestCase):
    def test_usb_siblings_match_asic_not_first_device(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            usb = root / 'usb'
            usb.mkdir()
            (usb / 'idVendor').write_text('8086')
            (usb / 'serial').write_text('ASIC-2\n')
            for index in (2, 6):
                node = root / f'video{index}'
                node.mkdir()
                (node / 'name').write_text('Intel RealSense Depth Camera')
                interface = usb / f'interface-{index}'
                interface.mkdir()
                (node / 'device').symlink_to(interface)
                self.assertEqual(realsense_usb(index, root), usb)
            self.assertIsNone(realsense_usb(0, root))
            sdk, ctx = Mock(), Mock()
            other, selected = Mock(), Mock()
            for dev in (other, selected):
                dev.supports.side_effect = lambda key: key != sdk.camera_info.physical_port
            other.get_info.return_value = 'OTHER'
            selected.get_info.side_effect = lambda key: (
                'ASIC-2' if key == sdk.camera_info.asic_serial_number else 'MODULE-2')
            ctx.query_devices.return_value = [other, selected]
            self.assertIs(match_device(sdk, ctx, usb), selected)
            ctx.query_devices.return_value = [other]
            with self.assertRaises(RuntimeError):
                match_device(sdk, ctx, usb)


@unittest.skipIf(rs is None, 'Optional RealSense SDK is not installed')
class DepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        intrinsics = rs.intrinsics()
        intrinsics.width, intrinsics.height = 80, 60
        intrinsics.fx = intrinsics.fy = 50.0
        intrinsics.ppx, intrinsics.ppy = 40.0, 30.0
        intrinsics.model = rs.distortion.none
        intrinsics.coeffs = [0.0] * 5
        raw = np.full((60, 80), 800, dtype=np.uint16)
        raw[0, :2] = (0, 65535)
        self.frame = DepthFrame(raw, intrinsics, 0.5, 'D455', time.time(), time.monotonic())
        self.state = DashboardState()
        self.state.set_camera_status('side', True, 6, 'YUYV', 'running')

    def start_api(self):
        self.server = LocalAPIServer(self.state, Mock(), Mock())
        self.token = self.server.start(0)
        self.addCleanup(self.server.stop)
        self.client = build_opener(ProxyHandler({}))

    def get(self, path, expected=200):
        req = Request(f'http://127.0.0.1:{self.server.port}/api/v1/{path}',
                      headers={'Authorization': f'Bearer {self.token}'})
        try:
            response = self.client.open(req, timeout=2)
        except HTTPError as exc:
            response = exc
        with response:
            self.assertEqual(response.status, expected, path)
            return response.headers, response.read()

    def test_same_frame_png_point_and_holes(self):
        self.start_api()
        self.state.set_camera_frame('side', b'first', self.frame)
        headers, data = self.get('cameras/side/frame.jpg')
        self.assertEqual(data, b'first')
        frame_id = headers['X-Frame-Id']
        meta = json.loads(self.get('status')[1])['cameras']['side']['depth']
        self.assertEqual(meta['frame_id'], frame_id)
        self.assertEqual(meta['scale_mm'], 0.5)
        next_frame = replace(self.frame, received=time.monotonic(), raw=np.full_like(self.frame.raw, 1200))
        self.state.set_camera_frame('side', b'second', next_frame)
        headers, data = self.get('cameras/side/depth.png?frame_id=' + frame_id)
        self.assertEqual(headers['X-Frame-Id'], frame_id)
        self.assertEqual(float(headers['X-Depth-Scale-Mm']), 0.5)
        raw = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertEqual(raw.dtype, np.uint16)
        np.testing.assert_array_equal(raw, self.frame.raw)
        url = 'cameras/side/point?x=65&y=30'
        older = json.loads(self.get(url + '&frame_id=' + frame_id)[1])
        self.assertEqual(older['xyz_mm'], [200, 0, 400])
        self.assertAlmostEqual(older['distance_mm'], 447.214, places=2)
        self.assertEqual(json.loads(self.get(url)[1])['depth_mm'], 600)
        for x in (0, 1):
            hole = json.loads(self.get(f'cameras/side/point?x={x}&y=0&frame_id={frame_id}')[1])
            self.assertFalse(hole['valid'])
            self.assertIsNone(hole['xyz_mm'])
            self.assertIsNone(hole['depth_mm'])
        for query in ('x=-1&y=0', 'x=0&y=60', 'x=1', 'x=1&x=2&y=3', 'x=3.5&y=2'):
            self.get('cameras/side/point?' + query, 400)
        self.get('cameras/side/point?x=0&y=0&frame_id=1', 409)

    def test_expiry_stop_and_rgb_only(self):
        self.start_api()
        old = replace(self.frame, received=time.monotonic() - MAX_DEPTH_AGE - 1)
        self.state.set_camera_frame('side', b'stale', old)
        for path in ('frame.jpg', 'depth.png', 'point?x=1&y=2'):
            self.get('cameras/side/' + path, 503)
        self.get('cameras/side/depth.png?frame_id=' + old.frame_id, 409)
        self.assertIsNone(self.state.status()['cameras']['side']['depth'])
        self.state.set_camera_frame('side', b'fresh', self.frame)
        self.state.set_camera_status('side', False, 6, 'YUYV', 'stopped')
        self.state.set_camera_frame('side', b'late', self.frame)
        self.get('cameras/side/frame.jpg', 503)
        self.get('cameras/side/depth.png', 503)
        self.state.set_camera_status('side', True, 6, 'YUYV', 'RGB')
        self.state.set_camera_frame('side', b'rgb-only')
        headers, data = self.get('cameras/side/frame.jpg')
        self.assertEqual(data, b'rgb-only')
        self.assertNotIn('X-Frame-Id', headers)
        self.get('cameras/side/depth.png?frame_id=' + self.frame.frame_id, 409)

    def test_toggle_letterbox_measurement_and_expiry(self):
        panel = CameraPanel('Side', 'side', 6, 'YUYV', self.state)
        self.addCleanup(panel.close)
        panel.resize(820, 360)
        panel.show()
        worker = CameraWorker(6, 80, 60, 30, 'YUYV')
        panel.worker = worker
        worker.frame_ready.connect(panel._receive_frame)
        bgr = np.zeros((60, 80, 3), np.uint8)
        with patch.object(DepthFrame, 'colorize', side_effect=AssertionError('hidden depth rendered')):
            worker._publish(bgr, self.frame)
        self.assertTrue(panel.depth_toggle.isVisible())
        self.assertFalse(panel.depth_preview.isVisible())
        self.assertIsNotNone(self.state.depth_frame('side'))
        panel.depth_toggle.click()
        self.app.processEvents()
        worker._publish(bgr, self.frame)
        self.assertTrue(panel.depth_preview.isVisible())
        for view in (panel.preview, panel.depth_preview):
            rect = view.image_rect()
            self.assertFalse(rect.contains(QPoint(1, 1)))
            QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(1, 1))
            self.assertIsNone(panel.preview.marker)
            QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=rect.topLeft())
            self.assertIn('无有效深度', panel.depth_readout.text())
            QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=rect.center())
            self.assertEqual(panel.preview.marker, panel.depth_preview.marker)
            self.assertIn('400.0', panel.depth_readout.text())
            QTest.mouseClick(view, Qt.MouseButton.RightButton, pos=rect.center())
            self.assertIsNone(panel.depth_preview.marker)
        panel._depth = replace(self.frame, received=time.monotonic() - MAX_DEPTH_AGE - 1)
        panel._expire_depth()
        self.assertFalse(panel.depth_toggle.isVisible())
        self.assertFalse(panel.depth_preview.isVisible())
        self.assertFalse(panel.depth_readout.text())
        self.assertTrue(panel.preview.pixmap().isNull())
        panel.show_frame(QImage(80, 60, QImage.Format.Format_RGB32), b'rgb')
        self.assertFalse(panel.depth_toggle.isVisible())


if __name__ == '__main__':
    unittest.main()
