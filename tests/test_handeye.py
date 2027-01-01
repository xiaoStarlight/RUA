"""Offline checks for passive calibration and the real, reversed SO-101 mapping."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from rua.handeye import (BOARD, REFERENCE, Kinematics, check_side, depth_check, distinct,
                         evaluate, joint_angles, load_solver, read_views, refine_two_sessions, stable_window)
from rua.handeye_capture import STEPS, guide, sample, tilt_hint
from rua.hardware import _TELEMETRY
from rua.jaw_height import HeightEstimator, JawModel, gripper_angle, lowest, transform


class PassiveTests(unittest.TestCase):
    def test_torque_stops_acquisition_immediately(self):
        bus = Mock(spec=['readTxRx'])
        telemetry = _TELEMETRY.pack(1514, 0, 0, 120, 25, 0, 0)
        bus.readTxRx.side_effect = lambda sid, *_: (bytes([int(sid == 2)]) + bytes(15) + telemetry, 0, 0)
        with self.assertRaisesRegex(RuntimeError, 'ID 2'):
            sample(bus)
        self.assertEqual(bus.readTxRx.call_count, 2)

    def test_requires_stillness_before_and_after_both_frames(self):
        samples = [dict(time=i * .15, raw=[1600, 990, 2345, 2111, 1678, 2000], stationary=True)
                   for i in range(7)]
        self.assertTrue(stable_window(samples, .82, .85))
        self.assertTrue(stable_window(samples, .82))
        self.assertFalse(stable_window(samples, .32))
        self.assertFalse(stable_window(samples, .82, .94))
        self.assertFalse(stable_window(samples, .62, .85))
        samples[2]['raw'][4] += 5
        self.assertFalse(stable_window(samples, .82, .85))
        self.assertFalse(stable_window(samples, .82))

    def test_tilt_changes_lowest_vertex_and_preserves_negative_clearance(self):
        points = np.array([[0., 0., .005], [-.020, 0., 0.]])
        pose = np.eye(4)
        pose[2, 3] = -.008
        index, clearance, _ = lowest(pose, points)
        self.assertEqual(index, 0)
        self.assertAlmostEqual(clearance, 3.)
        pose[:3, :3] = cv2.Rodrigues(np.array([0., np.pi / 6, 0.]))[0]
        index, clearance, _ = lowest(pose, points)
        self.assertEqual(index, 1)
        self.assertAlmostEqual(clearance, -2.)

    def test_jaw_profile_prevents_extrapolation_to_old_grasp(self):
        profile = dict(id1_anchor=1514, id1_range=[1511, 1598], angle_rad=-.1)
        self.assertAlmostEqual(gripper_angle(profile, 1514), -.1)
        with self.assertRaisesRegex(ValueError, '开度'):
            gripper_angle(profile, 1728)

    def test_gripper_change_does_not_count_as_pose_or_joint_rotation(self):
        a = [1600, 1024, 2048, 2560, 1536, 2048]
        b = [1900, *a[1:]]
        self.assertFalse(distinct(b, [a]))
        np.testing.assert_allclose(joint_angles(a), joint_angles(b))
        np.testing.assert_allclose(np.rad2deg(joint_angles(a)), [0, -45, 45, 0, -90])

    def test_guided_validation_rejects_extreme_wrist_roll(self):
        for index in range(len(STEPS)-3, len(STEPS)):
            self.assertFalse(guide(index, 2357, 992)[0])
        self.assertTrue(guide(12, 992, 992)[0])

    def test_pan_and_roll_alone_need_elbow_and_pitch_changes(self):
        poses = [[1514, 973, 2991, 2123, 1997, 2081], [1514, 973, 2991, 2123, 1998, 2331]]
        self.assertIn('ID 4', tilt_hint(poses, [1514, 973, 2990, 2121, 2049, 1929]))
        poses.append([1514, 973, 2990, 1950, 2049, 1929])
        self.assertIn('ID 3', tilt_hint(poses, [1514, 1001, 2990, 2119, 2044, 2122]))
        self.assertEqual(tilt_hint(poses, [1514, 1001, 2777, 2119, 2044, 2122]), '')

    def test_board_shift_and_invalid_session_rejected(self):
        ref = SimpleNamespace(corner_ids=np.arange(9), corners_px=np.arange(18).reshape(9, 2))
        moved = SimpleNamespace(corner_ids=ref.corner_ids, corners_px=ref.corners_px + [4, 0])
        with self.assertRaisesRegex(ValueError, '移动'):
            check_side(ref, moved)
        with TemporaryDirectory() as tmp:
            (Path(tmp) / 'INVALIDATED.txt').touch()
            with self.assertRaisesRegex(ValueError, '作废'):
                read_views(Path(tmp), None, None)

    def test_depth_validation_rejects_bias_and_missing_pixels(self):
        obj = np.zeros((8, 3))
        spec = SimpleNamespace(corner_obj_points=lambda: obj)
        det = SimpleNamespace(corner_ids=np.arange(8), corners_px=np.arange(16).reshape(-1, 2) + 100)
        pose = np.eye(4)
        pose[2, 3] = .4
        for raw, ok in [(0, False), (65535, False), (400, True), (419, False)]:
            depth = np.full((480, 640), raw, np.uint16)
            self.assertEqual(depth_check(spec, det, pose, depth, 1.)['consistent'], ok)


@unittest.skipUnless((REFERENCE / 'deepmind/charuco_lib.py').is_file(), 'Optional DeepMind reference bundle')
class GeometryTests(unittest.TestCase):
    def test_wrist_rgb_recovers_contact_and_raised_jaw_without_depth(self):
        lib = load_solver(REFERENCE)
        board = lib.CharucoBoardSpec(**BOARD)
        urdf = REFERENCE / 'SO101/so101_new_calib_camera.urdf'
        jaw = JawModel(urdf)
        fixed, moving = jaw.fingers(-.1)
        np.testing.assert_allclose(jaw.fingers(0.)[0], fixed)
        self.assertGreater(np.max(np.linalg.norm(jaw.fingers(0.)[1] - moving, axis=1)), .007)
        k = np.array([[330., 0, 320], [0, 330, 220], [0, 0, 1]])
        d = np.zeros(5)
        camera_ee = lib.make_se3(np.eye(3), [0, 0, .12])
        intr = dict(K=k.tolist(), D=d.tolist(), width=640, height=480)
        with TemporaryDirectory() as tmp:
            from rua.handeye import JOINT_IDS, write_json
            path = Path(tmp) / 'calibration.json'
            write_json(path, dict(mapping=JOINT_IDS, board_spec=BOARD, wrist_intrinsics=intr,
                                  offsets={'dq_rad': [0.]*5}, T_base_board=np.eye(4)))
            profile = dict(id1_anchor=1514, id1_range=[1511, 1598], angle_rad=-.1,
                           calibration=str(path), T_wrist_ee=camera_ee, wrist_intrinsics=intr)
            estimator = HeightEstimator(REFERENCE, profile)
            for gap in (0., .045):
                z = max(transform(camera_ee, f)[:, 2].max() for f in (fixed, moving)) + gap
                px = cv2.projectPoints(board.corner_obj_points(), np.zeros(3),
                                       np.array([-.119, -.085, z]), k, d)[0].reshape(-1, 2)
                det = lib.DetectionResult(px, np.arange(len(px)), 1., None, 0.)
                result, _ = estimator.measure(lib, board, det, [1514, 1030, 2810, 3114, 911, 2054])
                self.assertAlmostEqual(result['lowest_mm'], gap * 1000, places=3)
                self.assertFalse(result['motion_enabled'])
            (path.parent / 'INVALIDATED.txt').touch()
            with self.assertRaisesRegex(ValueError, '作废'):
                HeightEstimator(REFERENCE, profile)

    def test_synthetic_camera_and_board_recovery(self):
        lib = load_solver(REFERENCE)
        spec = lib.CharucoBoardSpec(**BOARD)
        arm = Kinematics(REFERENCE / 'SO101/so101_new_calib_camera.urdf')
        k = np.array([[330., 0, 320], [0, 330, 220], [0, 0, 1]])
        d = np.zeros(5)
        camera = lib.make_se3(cv2.Rodrigues(np.array([.03, -.2, .06]))[0], [.01, .035, -.09])
        base_q = np.deg2rad([0., -25., 15., 80., -45.])
        board = arm.fk(base_q) @ camera @ lib.make_se3(np.eye(3), [-.119, -.085, .29])
        poses, detections = [], []
        for delta in ([0]*5, [8, 0, 0, 0, 16], [-6, 4, 0, 0, -25], [0, 0, 7, -6, 0],
                      [-4, 0, 0, -9, 10], [5, -10, 4, 8, -18], [4, -2, 4, -4, 10]):
            pose = arm.fk(base_q + np.deg2rad(delta))
            target = np.linalg.inv(pose @ camera) @ board
            rv, tv = lib.rvec_tvec_from_se3(target)
            px = cv2.projectPoints(spec.corner_obj_points(), rv, tv, k, d)[0].reshape(-1, 2)
            poses.append(pose)
            detections.append(lib.DetectionResult(px, np.arange(len(px)), 1., target, 0.))
        result = lib.solve_eye_in_hand(poses[:-1], detections[:-1], spec, k, d)
        np.testing.assert_allclose(result['T_ee_cam'], camera, atol=1e-5)
        err = evaluate(lib, spec, detections[-1], poses[-1], result['T_ee_cam'], result['T_base_board'], k, d)
        self.assertLess(err['max_corner_mm'], .01)

        # Moving the whole rig between sessions should change only the board pose.
        shift = lib.make_se3(cv2.Rodrigues(np.array([.02, 0, .08]))[0], [.02, -.01, .005])
        cam, first, second = refine_two_sessions(lib, spec, k, d, camera, board,
                                                  [(poses, detections), ([shift @ p for p in poses], detections)])
        np.testing.assert_allclose(cam, camera, atol=1e-5)
        np.testing.assert_allclose(first, board, atol=1e-5)
        np.testing.assert_allclose(second, shift @ board, atol=1e-5)
