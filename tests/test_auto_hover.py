"""Closed-loop tests with synthetic vision and the simulated Seeed bus."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage
import cv2
import numpy as np

from rua.auto_hover import AutoHover
from rua.hardware import SERVO_IDS
from rua.hover_control import check_progress, correction, feedback_ready
from rua.hover_drive import HoverDrive
from rua.limits import ServoLimitStore
from test_servo_viewer import SimulatedBus


RAW = [1793, 1027, 2789, 2486, 1641, 2094]
LIMITS = {sid: dict(min=500, max=3000, configured=True) for sid in SERVO_IDS}


def fk(q):
    # Local test rig. Pan drives X, shoulder drives Y, elbow drives Z.
    t = np.eye(4)
    t[:3, 3] = q[:3] * [0.2, -.1, .14]
    return t


EST = SimpleNamespace(arm=SimpleNamespace(fk=fk), cal={'offsets': {'dq_rad': [0.]*5}}, wrist_ee=np.eye(4))


def measurement(raw, delta=(6., -8.)):
    delta = np.asarray(delta)
    return dict(raw=raw, edge_fraction=[.8, .9], tilt_deg=23., error_mm=np.linalg.norm(delta),
                seed_error_mm=np.linalg.norm(delta), target_shift_mm=0., clearance_mm=55.,
                delta_xy_mm=delta, pad_midpoint_xy_mm=[120., 118.]-delta, pad_ee_m=[-.02, 0., 0.],
                T_wrist_board=np.eye(4), ibvs_pad_mm_s=np.r_[delta * .6, 0.])


class ControlTests(unittest.TestCase):
    def test_pan_and_shoulder_follow_visual_error_under_static_load(self):
        goals = RAW.copy()
        goals[4] += 12
        plan = correction(EST, measurement(RAW), goals, LIMITS, 0)
        targets = plan['targets']
        self.assertEqual(targets[:2], RAW[:2])
        self.assertEqual(sum(targets[2:5]), sum(goals[2:5]))
        self.assertGreater(targets[5], RAW[5])
        self.assertGreater(targets[4], goals[4])
        self.assertAlmostEqual(plan['predicted_mm'][2], 0.)
        self.assertLess(np.linalg.norm(plan['predicted_mm']), 3.2)
        self.assertIsNone(correction(EST, measurement(RAW, (1., 2.)), RAW, LIMITS, 0))

    def test_bad_perception_limits_and_singular_configuration_block_steps(self):
        for change in [dict(tilt_deg=38), dict(clearance_mm=38), dict(edge_fraction=[.9, .2]),
                       dict(ibvs_pad_mm_s=[-6, 8, 0]), dict(target_shift_mm=4), dict(seed_error_mm=np.nan)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                correction(EST, dict(measurement(RAW), **change), RAW, LIMITS, 0)
        with self.assertRaisesRegex(ValueError, '限位'):
            correction(EST, measurement(RAW), RAW, {**LIMITS, 6: dict(LIMITS[6], max=RAW[5])}, 0)
        with self.assertRaisesRegex(ValueError, '奇异'):
            correction(SimpleNamespace(**{**vars(EST), 'arm': SimpleNamespace(fk=lambda q: np.eye(4))}),
                       measurement(RAW), RAW, LIMITS, 0)

    def test_feedback_tolerates_backlash_but_stops_on_large_drift(self):
        view = measurement(RAW)
        plan = correction(EST, view, RAW, LIMITS, 0)
        good = measurement(plan['targets'], [4., -6.])
        check_progress(view, view, good, plan)
        check_progress(view, view, view, plan)
        check_progress(view, view, measurement(RAW, [8., -9.]), plan)
        for bad in [measurement(RAW, [11., -14.]), dict(good, clearance_mm=47.)]:
            with self.assertRaises(ValueError):
                check_progress(view, view, bad, plan)

    def test_low_start_needs_separation_and_rises_before_xy(self):
        view = dict(measurement(RAW, [5, -68]), clearance_mm=21.)
        with self.assertRaises(ValueError):
            correction(EST, view, RAW, LIMITS, 0)
        near = dict(measurement(RAW), clearance_mm=21.)
        with self.assertRaises(ValueError):
            correction(EST, near, RAW, LIMITS, 0, lifting=True)
        plan = correction(EST, view, RAW, LIMITS, 0, lifting=True)
        np.testing.assert_allclose(plan['predicted_mm'], [0, 0, -2.8], atol=.2)
        check_progress(view, view, dict(view, clearance_mm=23.8), plan)
        check_progress(view, view, dict(view, clearance_mm=20.1), plan)
        for bad in [dict(view, clearance_mm=16.), dict(view, clearance_mm=24., pad_midpoint_xy_mm=[120., 160.])]:
            with self.assertRaises(ValueError):
                check_progress(view, view, bad, plan)

    def test_feedback_frames_follow_motion_and_are_between_stationary_reads(self):
        a = dict(raw=RAW, goals=RAW, time=1., stationary=True)
        b = dict(a, time=1.15)
        self.assertTrue(feedback_ready([a,b], 1.1, 1.11))
        self.assertFalse(feedback_ready([a,b], .99, 1.11))
        self.assertFalse(feedback_ready([dict(a, stationary=False),b], 1.1, 1.11))
        self.assertFalse(feedback_ready([dict(a, goals=None),b], 1.1, 1.11))

    def test_elbow_load_is_bounded_before_wrist_motion(self):
        view = dict(measurement(RAW, [5, -68]), clearance_mm=21.)
        goals = RAW
        for index in range(4):
            plan = correction(EST, view, goals, LIMITS, index, lifting=True, elbow=True)
            self.assertEqual(plan['increment'], [0, 0, 0, -10, 0, 0])
            goals = plan['targets']
        with self.assertRaises(ValueError):
            correction(EST, view, goals, LIMITS, 4, lifting=True, elbow=True)


class DriveTests(unittest.TestCase):
    def setUp(self):
        self.port = self.enterContext(patch('scservo_sdk.port_handler.PortHandler')).return_value
        self.port.is_using = False
        self.sim = SimulatedBus(self.port)
        self.sim.positions.update(dict(zip(SERVO_IDS, RAW)))

    def test_stale_moved_outside_and_latched_hold_never_write(self):
        from scservo_sdk.sms_sts import sms_sts
        for case in ('stale', 'moved', 'outside', 'latched', 'fault'):
            drive = HoverDrive(LIMITS, {})
            drive.servo_handler = sms_sts(self.port)
            self.sim.positions.update(dict(zip(SERVO_IDS, RAW)))
            if case == 'moved':
                self.sim.positions[4] += 4
            if case == 'outside':
                self.sim.positions[4] = 3001
            if case == 'latched':
                drive.latch_emergency()
            if case == 'fault':
                self.sim.faults[4] = 2
            drive.dispatch(dict(raw=RAW, previous=None, targets=None, captured_at=time.time()-(case == 'stale')))
            self.assertEqual(self.sim.frames, [], case)

    def test_full_loop_holds_then_moves_rechecks_and_releases(self):
        self.run_window(direct=False)

    def test_one_click_raises_from_rest_and_stops_on_lost_target(self):
        self.run_window(direct=True)

    def run_window(self, direct):
        app = QApplication.instance() or QApplication([])
        app.setQuitOnLastWindowClosed(False)
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, XDG_CONFIG_HOME=str(root)))
        store = ServoLimitStore()
        for sid in SERVO_IDS:
            store.set(sid, 500, 3000)
        self.enterContext(patch('rua.hover_drive.FOLLOWER', root))
        self.enterContext(patch('rua.hover_drive.subprocess.run', return_value=SimpleNamespace(returncode=1)))
        lib = self.enterContext(patch('rua.handeye_capture.load_solver')).return_value
        lib.detect_charuco.return_value = SimpleNamespace(n_corners=10, corner_ids=np.arange(10),
                                                         corners_px=np.arange(20).reshape(-1, 2))
        (root / 'view-01').mkdir()
        (root / 'run').mkdir()
        frame = np.zeros((480, 640, 3), np.uint8)
        cv2.imwrite(str(root / 'view-01/side.png'), frame)
        args = SimpleNamespace(reference=root, session=root/'run', front=0, side=6, extend=None, height=False)

        def align(image, wrist, raw, target):
            if direct:
                if raw[3] < RAW[3]:
                    raise ValueError('目标丢失')
                return dict(measurement(raw, [4., -66.]), clearance_mm=21.), image
            delta = np.array([6., -8.]) - [(raw[5]-RAW[5])*.31, (raw[4]-RAW[4])*(-.15)]
            return measurement(raw, delta), image

        window = AutoHover(args, SimpleNamespace(est=EST, align=align),
                           dict(source=str(root), target_xyh_mm=[120., 118., 25.],
                                views=[dict(raw=RAW if direct else [*RAW[:-1], 2100])]))
        window.start_cameras = Mock()
        image = QImage(640, 480, QImage.Format.Format_BGR888)
        image.fill(0)

        def wait_for(condition):
            deadline = time.monotonic() + 8
            while not condition():
                stamp = time.time()
                window.frames[0] = stamp, image, None
                window.frames[1] = stamp, image, SimpleNamespace(captured_at=stamp, png=b'', metadata=lambda: {})
                for sid, (_, _, goal) in self.sim.goals.copy().items():
                    self.sim.positions[sid] = goal
                app.processEvents()
                if time.monotonic() > deadline:
                    self.fail(f'{window.mode} {window.hint.text()}')
                time.sleep(.01)

        window.start()
        try:
            if not direct:
                wait_for(window.begin.isEnabled)
                self.assertEqual(len(self.sim.frames), 0)
                window.begin.click()
            wait_for(window.run_button.isEnabled)
            self.assertEqual(len(self.sim.frames), 0 if direct else 1)
            window.run_button.click()
            wait_for(lambda: window.mode == 'stopped')
            self.assertEqual([self.sim.frames[0][i][0] for i in SERVO_IDS], RAW)
            if direct:
                self.assertIn('未能及时', window.hint.text())
                self.assertEqual(len(self.sim.frames), 2)
                self.assertLess(self.sim.frames[-1][4][0], RAW[3])
                self.assertEqual(window.steps, 0)
            else:
                self.assertIn('悬停完成', window.hint.text())
                self.assertEqual(len(self.sim.frames), 3)
            self.assertTrue(window.powered)
            self.assertFalse(window.close())
            window.stop_key.activated.emit()
            wait_for(lambda: window.mode == 'released')
            self.assertTrue(all(goal[0] == 0 for goal in self.sim.goals.values()))
            self.assertFalse(window.powered)
        finally:
            window.finish('模拟结束')
