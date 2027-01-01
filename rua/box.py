"""Locate the lined cardboard tray on the RUA bench and track a carried cube."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .handeye import joint_angles, read_json, side_rays


# Matched near corner in the fixed and wrist images gave 44–51 mm above
# the board. The thin upper edge has holes in the registered depth map.
RIM_MM = 48.
RIM_PX = np.array([[282, 210], [419, 253], [377, 418], [220, 361]])


def cardboard(image):
    b, g, r = cv2.split(image.astype(np.int16))
    return ((r > 68) & (r-b > 19) & (r-g > 8) & (g > b)).astype(np.uint8)


def box_geometry(seed):
    """Use fresh fixed-camera corners and liner depth, tied to this bench layout."""
    points, heights = [], []
    for row in seed['views']:
        folder = Path(seed['source']) / row['view']
        side = cv2.imread(str(folder/'side.png'))
        depth = cv2.imread(str(folder/'depth.png'), cv2.IMREAD_UNCHANGED)
        meta = read_json(folder/'sample.json')['side']
        pose = np.array(row['T_side_board'])
        mask = cardboard(side[193:440, 185:455])
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            raise ValueError('未找到工作台上的纸盒')
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        # A folded corner sometimes creates a short fifth edge.
        corners = cv2.approxPolyDP(hull, .024*cv2.arcLength(hull, True), True).reshape(-1, 2) + [185, 193]
        if len(corners) != 4:
            raise ValueError('未能确定四个盒角')
        order = np.linalg.norm(RIM_PX[:, None]-corners, axis=2).argmin(axis=1)
        xy = corners[order]
        if max(np.linalg.norm(xy-RIM_PX, axis=1)) > 12:
            raise ValueError('纸盒偏离已测量的工作台位置')
        rays = side_rays(SimpleNamespace(corners_px=xy), meta) @ pose[:3, :3]
        origin = np.linalg.inv(pose)[:3, 3]*1000
        rim = origin + rays*((-RIM_MM-origin[2])/rays[:, 2:])
        points.append(rim)
        y, x = np.where(cv2.fillConvexPoly(np.zeros_like(mask, np.uint8),
                        np.rint((xy-xy.mean(0))*.32+xy.mean(0)-[185, 193]).astype(np.int32), 1))
        y, x = y+193, x+185
        if np.mean(side[y, x].min(axis=1) > 145) < .65:
            raise ValueError('纸盒内衬有遮挡')
        rays = side_rays(SimpleNamespace(corners_px=np.c_[x, y]), meta) @ pose[:3, :3]
        h = -(origin[2]+rays[:, 2]*depth[y, x]*meta['scale_mm'])
        good = h[(h > -3) & (h < 14)]
        if len(good) < 400:
            raise ValueError('纸盒中央没有足够的有效深度')
        heights.append(np.median(good))
    rim = np.median(points, axis=0)
    if np.max(np.ptp(points, axis=0)) > 12:
        raise ValueError('纸盒边沿位置不稳定')
    # Aim slightly closer to the base for wrist joint travel and finger clearance.
    target = rim[:, :2].mean(axis=0) + [10., 11.]
    if cv2.pointPolygonTest(rim[:, :2].astype(np.float32), tuple(target), True) < 41:
        raise ValueError('纸盒落点余量不足')
    # The empty hand only needs to clear the rim for the final inspection.
    return dict(rim_mm=rim, target_xy_mm=target, floor_mm=float(np.median(heights)),
                transport_height_mm=89., release_height_mm=34., retreat_height_mm=RIM_MM+14.)


def project(est, pose, xyz_mm):
    return cv2.projectPoints(np.asarray(xyz_mm)*.001, pose[:3, :3], pose[:3, 3], est.k, est.d)[0].reshape(-1, 2)


def rim_match(image, pixels):
    """Fraction of the visible reference rim near brown cardboard pixels."""
    outlines = np.zeros(image.shape[:2], np.uint8)
    cv2.polylines(outlines, [np.rint(pixels).astype(np.int32)], True, 1, 1)
    if outlines.sum() < 90:
        return 0.
    distance = cv2.distanceTransform(1-cardboard(image), cv2.DIST_L2, 3)
    return float(np.mean(distance[outlines > 0] < 15))


def check_transfer_view(reference, side, view):
    """The carrying arm can cover most of the fixed camera's board."""
    ids, i, j = np.intersect1d(reference.corner_ids, side.corner_ids, return_indices=True)
    if len(ids) >= 3:
        errors = np.linalg.norm(reference.corners_px[i]-side.corners_px[j], axis=1)
        if np.median(errors) > 2.:
            raise ValueError('固定相机或标定板发生位移')
    wrist_rim = view['rim_match']
    fixed_rim = view['fixed_rim_match']
    if len(ids) < 6 and (wrist_rim < .30 or (fixed_rim < .20 and view['pose_source'] != 'charuco')):
        raise ValueError('等待腕部和固定相机重新确认盒口')
    if max(wrist_rim, fixed_rim) < .32:
        raise ValueError('未找到纸盒边沿')


def red_in_box(image, red, pose, est, box):
    """Test visible red inside the opening after the fingers have moved clear."""
    rim = np.copy(box['rim_mm'])
    rim[:, :2] = rim[:, :2].mean(0)*.26 + rim[:, :2]*.74
    rim[:, 2] = -box['floor_mm']-25.
    mask = cv2.fillConvexPoly(np.zeros_like(red), np.rint(project(est, pose, rim)).astype(np.int32), 1)
    b, g, r = cv2.split(image.astype(np.int16))
    strong = (red & mask & (r-g > 60) & (r-b > 45)).astype(np.uint8)
    contours = cv2.findContours(strong, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return max(map(cv2.contourArea, contours), default=0.)


class BoxTracker:
    def __init__(self, detector, box):
        self.detector = detector
        self.est = detector.est
        self.box = box
        self.base = None

    def fk(self, raw):
        return self.est.arm.fk(joint_angles(raw) + self.est.cal['offsets']['dq_rad'])

    def anchor(self, view):
        ee = np.linalg.inv(view['T_wrist_board']) @ self.est.wrist_ee
        self.base = ee @ np.linalg.inv(self.fk(view['raw']))

    def observe(self, image, wrist, raw, red, phase):
        # The board exits the wrist field of view above the tray. Propagate
        # from its last reliable visual pose using *measured* joint changes.
        ee = self.base @ self.fk(raw)
        pose = self.est.wrist_ee @ np.linalg.inv(ee)
        source = 'local_fk'
        try:
            measured = self.detector.wrist_board(wrist)
            observed = np.linalg.inv(measured) @ self.est.wrist_ee
            if (np.linalg.norm(observed[:3, 3]-ee[:3, 3]) < .007 and
                    np.linalg.norm(observed[:3, :3]-ee[:3, :3]) < .08):
                pose = measured
                source = 'charuco'
        except ValueError:
            pass
        rim = project(self.est, pose, self.box['rim_mm'])
        score = rim_match(image, rim)
        if source == 'local_fk' and score < .23:
            raise ValueError('正在等待腕部重新看到标定板或纸盒边沿')
        candidates = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        contour = max(candidates, key=cv2.contourArea, default=np.empty((0, 1, 2), np.int32))
        area = cv2.contourArea(contour)
        if phase in ('raise_block', 'carry', 'place'):
            if not 3700 < area < 15000 or cv2.pointPolygonTest(contour, (322., 290.), True) < -10:
                raise ValueError('未能在夹指之间确认夹持的红块')
        xy = self.box['target_xy_mm']
        target = np.r_[xy, -self.box['floor_mm']]*.001
        view, overlay = self.detector.jaw_view(image, pose, raw, np.r_[xy, 25.], target, contour)
        area_inside = red_in_box(image, red, pose, self.est, self.box) if phase in ('retreat', 'recheck') else 0.
        view.update(target_source='box', pose_source=source, rim_match=score, held_area_px=area,
                    inside_area_px=area_inside)
        straight = cv2.undistortPoints(rim, self.est.k, self.est.d, P=self.est.k)[:, 0]
        cv2.polylines(overlay, [np.rint(straight).astype(np.int32)], True, (35, 180, 255), 2)
        return view, overlay
