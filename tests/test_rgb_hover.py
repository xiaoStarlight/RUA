"""Offline checks for the passive red cube experiment."""

import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from rua.handeye import REFERENCE
from rua.rgb_hover import centroid, check_static, cube_center, plane_target, reference_module, top_contour


class RedTargetTests(unittest.TestCase):
    def test_tracks_top_ignoring_darker_side_and_rejects_partial_or_multiple_targets(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[120:145, 310:350] = [15, 20, 145]
        frame[80:120, 310:350] = [30, 45, 230]
        np.testing.assert_allclose(centroid(top_contour(frame)), [[329.5, 99.5]])
        frame[280:320, 210:250] = [12, 30, 240]
        with self.assertRaises(ValueError):
            top_contour(frame)
        frame[:] = 0
        frame[185:210, :30] = [10, 50, 250]
        with self.assertRaises(ValueError):
            top_contour(frame)

    def test_background_pose_requires_visual_and_encoder_agreement(self):
        p = np.arange(16).reshape(-1, 2).astype(float)
        before = SimpleNamespace(corner_ids=np.arange(8), corners_px=p)
        after = SimpleNamespace(corner_ids=np.arange(3, 8), corners_px=p[3:]+.1)
        raw = [1514, 1109, 2827, 3119, 974, 2071]
        check_static(before, after, raw, raw)
        with self.assertRaises(ValueError):
            check_static(before, after, raw, [*raw[:-1], 2091])
        after.corners_px[0] += 2
        with self.assertRaises(ValueError):
            check_static(before, after, raw, raw)

    def test_visible_side_and_shadow_do_not_shift_cube_center(self):
        k = np.array([[330., 0, 320], [0, 330., 220], [0, 0, 1.]])
        top = np.array([[.108, .105, -.025], [.133, .105, -.025],
                        [.133, .130, -.025], [.108, .130, -.025]])
        visible = np.vstack([top, top + [0, 0, .025]])
        bright = top.copy()
        bright[2:, 1] -= .005
        for eye in ([.11, .07, -.17], [.15, .18, -.19]):
            pose = np.eye(4)
            pose[:3, 3] = eye

            def project(points):
                cam = (points - eye) @ k.T
                return cam[:, :2] / cam[:, 2:]

            xyz, dimensions = cube_center(project(visible), project(bright), k, pose, -.025)
            np.testing.assert_allclose(xyz, top.mean(0), atol=.0001)
            np.testing.assert_allclose(dimensions, [25, 25], atol=.1)
            with self.assertRaises(ValueError):
                cube_center(project(visible), project(bright), k, pose, -.012)

    @unittest.skipUnless((REFERENCE / 'deepmind/rgb_localization.py').is_file(), 'Optional DeepMind RGB scripts')
    def test_rgb_triangulation_and_plane_intersection_above_paper(self):
        rgb = reference_module(REFERENCE, 'rgb_localization')
        ibvs = reference_module(REFERENCE, 'ibvs').Ibvs
        k = np.array([[370., 0, 320], [0, 370., 240], [0, 0, 1.]])
        center = np.array([.120, .117, -.025])
        first = np.eye(4)
        first[:3, 3] = [.1, .12, -.21]
        second = np.eye(4)
        second[:3, 3] = [-.05, .09, -.38]
        second[:3, :3] = cv2.Rodrigues(np.array([0., .4, 0.]))[0]

        def project(pose, coordinates):
            inv = np.linalg.inv(pose)
            return cv2.projectPoints(coordinates, inv[:3, :3], inv[:3, 3], k, None)[0][:, 0]

        recovered = rgb.triangulate_matched_points(k, first, project(first, center),
                                                  k, second, project(second, center))
        np.testing.assert_allclose(recovered['center_3d_m'], center, atol=1e-6)
        square = center + .0125 * np.array([[-1, -1, 0], [-1, 1, 0], [1, 1, 0], [1, -1, 0]])
        for camera in (first, second):
            xyz, _ = plane_target(ibvs, project(camera, square), k, camera, recovered['center_3d_m'][2])
            np.testing.assert_allclose(xyz, center, atol=.001)
