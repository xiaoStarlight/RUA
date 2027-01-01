"""Passive RGB localization and hover alignment for one red cube on ChArUco."""

from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QApplication
import cv2
import numpy as np

from .handeye_capture import Capture
from .handeye import (BOARD, REFERENCE, SESSIONS, check_side, load_solver, read_json, side_pose,
                      side_rays, stable_window, write_json)
from .jaw_height import HEIGHT_DIR, HeightEstimator, lowest, projections, transform


def reference_module(reference, name):
    path = reference / 'deepmind' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def top_contour(image):
    # The illuminated top is brighter than the vertical red faces on this bench.
    b, g, r = cv2.split(image.astype(np.int16))
    mask = ((r > 190) & (r - g > 48) & (r - b > 30)).astype(np.uint8)
    candidates = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(contour)
        if area < 150:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 1 or y <= 1 or x+w >= image.shape[1]-1 or y+h >= image.shape[0]-1:
            continue
        a, b = cv2.minAreaRect(contour)[1]
        if max(a, b) < 1.85 * min(a, b) and area > .68 * a * b:
            candidates.append(contour[:, 0].astype(float))
    if len(candidates) != 1:
        raise ValueError('请让一块红方块的顶面完整可见，移开遮挡。')
    return candidates[0]


def centroid(uv):
    m = cv2.moments(uv.astype(np.float32))
    return np.array([[m['m10'], m['m01']]]) / m['m00']


def plane_target(ibvs, uv, k, board_camera, z):
    mask = cv2.fillPoly(np.zeros((480, 640), np.uint8), [np.rint(uv).astype(np.int32)], 255)
    pose = ibvs.ray_plane_contour_pose(mask, k[0, 0], k[1, 1], k[0, 2], k[1, 2], board_camera, z)
    if pose is None or pose['anisotropy'] >= 2.:
        raise ValueError('顶面轮廓不完整，请调整到可看清整块红方块的位置。')
    return np.array([pose['x_m'], pose['y_m'], z]), pose['anisotropy']


def cube_center(uv, bright, k, board_camera, z):
    """Recover an upright cube's top from its full silhouette, including shadow.

    On the top plane, the projection of the bottom face is a scaled copy of
    the top centered on the camera's XY. Undo this contraction only on the
    visible side faces. All pixel coordinates here are undistorted.
    """
    origin = board_camera[:3, 3]
    if not origin[2] < z < 0:
        raise ValueError('相机必须位于红块上方')

    def on_top(pixels):
        rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(k).T @ board_camera[:3, :3].T
        if np.any(rays[:, 2] <= 1e-6):
            raise ValueError('红块平面不在镜头前方')
        return rays[:, :2] * ((z - origin[2]) / rays[:, 2:])

    theta = np.deg2rad(cv2.minAreaRect(on_top(bright).astype(np.float32))[2])
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]])
    lo, hi = np.percentile(on_top(uv) @ rotation, [1, 99], axis=0)
    scale = 1 - z / origin[2]
    lo, hi = np.maximum(lo, lo / scale), np.minimum(hi, hi / scale)
    if not np.all((hi-lo > -.75*z) & (hi-lo < -1.25*z)):
        raise ValueError('红块轮廓尺寸不符，请抬高夹爪并移开遮挡。')
    return np.r_[origin[:2] + (hi+lo) @ rotation.T / 2, z], (hi-lo)*1000


def check_static(before, after, previous, raw):
    # A same-pose background may supply obscured corners only at initialization.
    common, i, j = np.intersect1d(before.corner_ids, after.corner_ids, return_indices=True)
    if (len(common) < 5 or np.max(np.abs(np.subtract(previous, raw))) > 2 or
            np.max(np.linalg.norm(before.corners_px[i] - after.corners_px[j], axis=1)) > 1.):
        raise ValueError('空板图与当前腕部姿态不匹配，不能引用空板位姿')


def read_sample(view):
    if (view.parent / 'INVALIDATED.txt').exists():
        raise ValueError(f'{view.parent} 已作废')
    record = read_json(view / 'sample.json')
    if not stable_window(record['history'], record['wrist_time'], record['side']['captured_at']):
        raise ValueError(f'{view} 图像与静止回读不匹配')
    images = [cv2.imread(str(view / f'{name}.png')) for name in ('front', 'side')]
    if any(im is None or im.shape != (480, 640, 3) for im in images):
        raise ValueError('需要两路 640×480 彩色图像')
    return record['history'][-1]['raw'], images, record['side']


class RGBTarget:
    def __init__(self, reference, profile):
        self.lib = load_solver(reference)
        self.spec = self.lib.CharucoBoardSpec(**BOARD)
        self.est = HeightEstimator(reference, profile)
        self.rgb = reference_module(reference, 'rgb_localization')
        self.ibvs = reference_module(reference, 'ibvs').Ibvs

    def wrist_uv(self, pixels):
        return cv2.undistortPoints(pixels, self.est.k, self.est.d, P=self.est.k)[:, 0]

    def wrist_board(self, detection):
        xy, ids = detection.corners_px, detection.corner_ids
        if detection.n_corners < 6 or cv2.contourArea(cv2.convexHull(xy.astype(np.float32))) < 12000:
            raise ValueError('请抬高前臂，让腕部看到至少 6 个分布较开的绿点。')
        pose, rms = self.lib.solve_board_pnp(xy, ids, self.spec, self.est.k, self.est.d)
        # A partially covered square can snap to a finger or cube edge. Refit
        # only when a well-spread majority agrees on the same board pose.
        if (pose is None or rms > 1.) and len(ids) >= 7:
            points = self.spec.corner_obj_points()[ids]
            ok, _, _, good = cv2.solvePnPRansac(points, xy, self.est.k, self.est.d,
                                                 iterationsCount=150, reprojectionError=1.6)
            if ok and len(good) >= max(6, .75*len(ids)):
                good = good.ravel()
                if cv2.contourArea(cv2.convexHull(xy[good].astype(np.float32))) >= 12000:
                    pose, rms = self.lib.solve_board_pnp(xy[good], ids[good], self.spec, self.est.k, self.est.d)
        if pose is None or not np.isfinite(rms) or rms > 1. or pose[:3, 2] @ pose[:3, 3] <= 0:
            raise ValueError('棋盘位姿不稳定，请调整视角。')
        return pose

    def localize(self, session, clear=None):
        if clear:
            previous, empty, _ = read_sample(clear)
            before, fixed = [self.lib.detect_charuco(im, self.spec) for im in empty]
        rows = []
        for view in sorted(session.glob('view-*')):
            raw, images, meta = read_sample(view)
            wrist, side = [self.lib.detect_charuco(im, self.spec) for im in images]
            if clear:
                check_side(fixed, side)
            if wrist.n_corners < 6 and clear:
                check_static(before, wrist, previous, raw)
                w = self.wrist_board(before)
            else:
                w = self.wrist_board(wrist)
            if side.n_corners < 8:
                raise ValueError('固定相机需要至少 8 个角点')
            s, rms = side_pose(self.lib, self.spec, side, meta)
            if not np.isfinite(rms) or rms > 1.:
                raise ValueError('固定相机板位姿不稳定')
            bw, bs = np.linalg.inv(w), np.linalg.inv(s)
            if np.linalg.norm(bw[:3, 3] - bs[:3, 3]) < .08:
                raise ValueError('两相机间距不足 8 cm')
            m = meta['intrinsics']
            k = np.array([[m['fx'], 0, m['cx']], [0, m['fy'], m['cy']], [0, 0, 1]])
            front_poly, side_poly = map(top_contour, images)
            u = self.wrist_uv(front_poly)
            v = (side_rays(SimpleNamespace(corners_px=side_poly), meta) @ k.T)[:, :2]
            tri = self.rgb.triangulate_matched_points(self.est.k, bw, centroid(u), k, bs, centroid(v))
            xyz = tri['center_3d_m']
            a, aw = plane_target(self.ibvs, u, self.est.k, bw, xyz[2])
            b, ab = plane_target(self.ibvs, v, k, bs, xyz[2])
            if (not (.01 < -xyz[2] < .05) or np.any(xyz[:2] < 0) or
                    np.any(xyz[:2] > np.array([.238, .170])) or np.linalg.norm(a-b) > .005):
                raise ValueError('红块超出板面或两路位置不一致，请核对目标。')
            rows.append(dict(view=view.name, xyh_mm=xyz * [1000, 1000, -1000],
                             wrist_xy_mm=a[:2]*1000, side_xy_mm=b[:2]*1000, anisotropy=[aw, ab],
                             contour_delta_mm=float(np.linalg.norm(a-b)*1000), wrist_corners=wrist.n_corners,
                             T_wrist_board=w, T_side_board=s, raw=raw))
            for im, poly in zip(images, (front_poly, side_poly)):
                cv2.polylines(im, [poly.astype(np.int32)], True, (40, 240, 65), 2, cv2.LINE_AA)
                cv2.drawMarker(im, tuple(np.rint(centroid(poly)[0]).astype(int)), (255, 255, 255), 0, 12, 2)
            if not cv2.imwrite(str(view / 'rgb-target.png'), np.hstack(images)):
                raise OSError('目标轮廓图保存失败')
        if len(rows) < 3:
            raise ValueError('需要至少 3 对停稳的双视角样本')
        coords = np.array([row['xyh_mm'] for row in rows])
        if np.max(np.ptp(coords, axis=0)) > 3.:
            raise ValueError('三维位置变化超过 3 mm，请检查方块有无移动。')
        result = dict(motion_enabled=False, clear_view=str(clear) if clear else None,
                      target_xyh_mm=np.median(coords, axis=0), range_mm=np.ptp(coords, axis=0), views=rows)
        write_json(session / 'rgb-target.json', result)
        return result

    def align(self, image, wrist, raw, seed):
        """Estimate a vertical hover error. The open-jaw geometry is provisional."""
        wrist_board = self.wrist_board(wrist)
        bw = np.linalg.inv(wrist_board)
        z = -seed[2] / 1000
        bright = top_contour(image)
        uv = self.wrist_uv(bright)
        initial, ratio = plane_target(self.ibvs, uv, self.est.k, bw, z)
        b, g, r = cv2.split(image.astype(np.int16))
        red = ((r > 90) & (r-g > 38) & (r-b > 25)).astype(np.uint8)
        middle = tuple(centroid(bright)[0])
        contour = next((c for c in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
                        if cv2.pointPolygonTest(c, middle, False) >= 0), None)
        if contour is None:
            raise ValueError('未找到完整的红块轮廓。')
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 1 or y <= 1 or x+w >= image.shape[1]-1 or y+h >= image.shape[0]-1:
            raise ValueError('红块靠近画面边缘，请调整到能看到完整轮廓的位置。')
        target, size = cube_center(self.wrist_uv(contour[:, 0].astype(float)), uv, self.est.k, bw, z)
        target_change = np.linalg.norm(target[:2]*1000 - seed[:2])
        if target_change > 3. or np.linalg.norm(initial-target) > .006:
            raise ValueError('红块与双相机初始位置不符，请检查遮挡或重新定位。')
        result, overlay = self.jaw_view(image, wrist_board, raw, seed, target, contour)
        result.update(anisotropy=ratio, bright_xy_mm=initial[:2]*1000, top_size_mm=size)
        return result, overlay

    def jaw_view(self, image, wrist_board, raw, seed, target, contour):
        """Measure the fingers with a target already localized in the board frame."""
        board_ee = np.linalg.inv(wrist_board) @ self.est.wrist_ee
        target_change = np.linalg.norm(target[:2]*1000 - seed[:2])
        z = target[2]
        if board_ee[2, 2] < .62:
            raise ValueError('请托稳前臂，让指尖更朝下。')
        profile = self.est.profile
        angle = profile['angle_rad'] + (raw[0] - profile['id1_anchor']) * 2*np.pi/4096
        fingers = self.est.jaw.fingers(angle)
        edge = cv2.Canny(cv2.GaussianBlur(image, (5, 5), 1.2), 18, 50)
        dist = cv2.distanceTransform(255-edge, cv2.DIST_L2, 5)
        inner, outlines, edges, heights = [], [], [], []
        for i, finger in enumerate(fingers):
            index, height, _ = lowest(board_ee, finger)
            heights.append(height)
            tip_depth = finger[:, 2].max() - finger[:, 2]
            head = np.vstack((finger[index], finger[tip_depth < .015]))
            _, line = projections(head, self.est.wrist_ee, self.est.k, self.est.d)
            outlines.append(line)
            yy, xx = np.nonzero(cv2.polylines(np.zeros_like(edge), [line], True, 255, 1))
            top = yy < yy.min() + 30
            edges.append(float(np.mean(dist[yy[top], xx[top]] <= 3)))
            pad = finger[tip_depth < .010, 0]
            inner.append(pad.min() if i == 0 else pad.max())

        # The fixed finger is offset from the optical axis and the moving finger
        # changes the center. Project the point vertically below the pad midpoint.
        pad_ee = np.array([np.mean(inner), 0., 0.])
        center = transform(board_ee, pad_ee)
        goal = np.r_[center[:2], z]
        delta = (target[:2] - center[:2]) * 1000
        k = self.est.k
        ibvs = self.ibvs(k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        goal_px = ibvs.project_ee_point(transform(np.linalg.inv(board_ee), goal),
                                        np.linalg.inv(self.est.wrist_ee))
        # Draw in the undistorted wrist image, using the same pinhole K as IBVS.
        target_cam = transform(wrist_board, target)
        uv = (k @ target_cam)[:2] / target_cam[2]
        aim = np.array([goal_px['u_px'], goal_px['v_px']])
        step = ibvs.compute_step(*uv, target_cam[2], *aim, np.linalg.inv(self.est.wrist_ee))
        twist = step['v_ee']
        pad_velocity = board_ee[:3, :3] @ (twist[:3] + np.cross(twist[3:], pad_ee))
        result = dict(motion_enabled=False, open_jaw_verified=False, raw=raw, edge_fraction=edges,
                      pad_ee_m=pad_ee, ibvs_pad_mm_s=pad_velocity*1000,
                      target_xy_mm=target[:2]*1000, target_shift_mm=target_change,
                      pad_midpoint_xy_mm=center[:2]*1000, delta_xy_mm=delta, error_mm=np.linalg.norm(delta),
                      visual_heights_mm=heights, clearance_mm=min(heights)-seed[2],
                      seed_error_mm=np.linalg.norm(seed[:2] - center[:2]*1000),
                      gap_mm=(inner[0]-inner[1])*1000, tilt_deg=np.degrees(np.arccos(np.clip(board_ee[2,2], -1, 1))),
                      target_px=uv, goal_px=aim, T_wrist_board=wrist_board)
        out = image.copy()
        for line in outlines:
            cv2.polylines(out, [line], True, (255, 200, 25), 1, cv2.LINE_AA)
        cv2.polylines(out, [contour.astype(np.int32)], True, (40, 240, 65), 2, cv2.LINE_AA)
        out = cv2.undistort(out, k, self.est.d)
        point, cross = (tuple(np.rint(v).astype(int)) for v in (uv, aim))
        cv2.line(out, point, cross, (0, 250, 250), 1, cv2.LINE_AA)
        cv2.circle(out, point, 5, (50, 255, 60), -1, cv2.LINE_AA)
        cv2.circle(out, cross, 12, (255, 220, 0), 2, cv2.LINE_AA)
        cv2.drawMarker(out, cross, (255, 220, 0), cv2.MARKER_CROSS, 32, 2)
        return result, out


class Hover(Capture):
    def __init__(self, args, detector, target):
        super().__init__(args)
        self.detector, self.target = detector, target
        self.limits = read_json(Path.home() / '.config/so_arm_viewer/limits.json')
        self.setWindowTitle('RUA  ·  红块悬停  /  只读 RGB')
        self.instructions.setText('全程托住前臂。先向上抬离桌面，保持夹爪张开。保持悬空，不碰红块。')
        self.next.setText('让绿色圆点靠近蓝色准星。停稳后自动记录，张开后的高度为试算值。')
        self.begin.hide()
        self.best = np.inf
        self.goal = 1

    def progress(self):
        self.title.setText('六轴失能  ·  红块悬停试验  ·  手动调姿')

    def update_sample(self):
        pair = self.read_frames()
        if pair is None:
            return
        now, stamp, _, images, detections = pair
        raw = now['raw']
        w = detections[0]
        self.info.setText(f'腕部 {w.n_corners} 个角点    ·    ID 1–6   {raw}')
        self.progress()
        try:
            if not 1720 <= raw[0] <= 1820:
                raise ValueError(f'先托起悬空，轻轻张开夹爪，ID 1 调到 1720–1820，当前 {raw[0]}。')
            result, overlay = self.detector.align(images[0], w, raw, self.target)
        except ValueError as exc:
            self.display_frames(images, detections)
            self.hint.setText(str(exc))
            return
        self.display_frames([overlay], [SimpleNamespace(corners_px=[])])
        error, clearance = result['error_mm'], result['clearance_mm']
        seed_error = result['seed_error_mm']
        self.title.setText(f'六轴失能    腕部 {error:.1f} / 双视角参照 {seed_error:.1f} mm    距块顶约 {clearance:.0f} mm')
        outside = [str(i) for i, v in enumerate(raw, 1) if not
                   self.limits[str(i)]['min'] <= v <= self.limits[str(i)]['max']]
        if clearance < 35:
            self.hint.setText('请先托高前臂，让夹指与红块之间留出至少约 4 厘米。')
        elif outside:
            self.hint.setText(f'ID {"、".join(outside)} 超出控制台限位，请换一个自然的悬停姿态。')
        elif min(result['edge_fraction']) < .45:
            self.hint.setText('夹指轮廓证据不足，请保持张开，换一个角度看红块。')
        elif result['tilt_deg'] > 35:
            self.hint.setText('腕部倾斜较大，请让夹爪更朝下。')
        else:
            self.hint.setText('保持悬空，绿点靠近蓝色准星后停稳约 2 秒。')
            if not stable_window(self.history, stamp):
                return
            aligned = max(error, seed_error) <= 5
            if aligned or error < self.best-1.:
                self.save_frames(pair)
                view = self.session / f'view-{len(self.saved):02d}'
                write_json(view / 'hover.json', result)
                if not cv2.imwrite(str(view / 'overlay.png'), overlay):
                    raise OSError('悬停图保存失败')
                self.best = error
                self.next.setText(f'已保存悬停观测    ·    最小估计偏差 {error:.1f} mm    ·    目标 5 mm 以内')
                print('hover', error, clearance, result['edge_fraction'], flush=True)
                if aligned:
                    self.finish(f'已记录悬停，偏差 {error:.1f} / {seed_error:.1f} mm。请托稳抬起，避开红块放回支撑处，关闭窗口。')


def capture_static(args, app):
    """Reuse RUA's read-only synchronized acquisition, with the target held still."""
    capture = Capture(args)
    try:
        capture.start()
        capture.timer.stop()
        start = time.monotonic()
        while time.monotonic() - start < 15:
            app.processEvents()
            time.sleep(.135)
            pair = capture.read_frames()
            if pair is None or time.monotonic() - start < 2.5:
                continue
            if stable_window(capture.history, pair[1], pair[2].captured_at):
                capture.save_frames(pair)
                if len(capture.saved) == 3:
                    return
        raise ValueError('未获得 3 对静止彩色图，请检查相机并保持机械臂静止。')
    finally:
        capture.finish('静态采集结束')


def new_session(prefix):
    root = SESSIONS.parent / 'rgb'
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-')
    return Path(tempfile.mkdtemp(prefix=prefix+stamp, dir=root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, nargs='?', help='静止红块的双视角会话')
    parser.add_argument('--capture', action='store_true', help='只读采集 3 对双视角画面')
    parser.add_argument('--clear', type=Path, help='相同姿态的空板样本目录')
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--profile', type=Path, default=HEIGHT_DIR / 'jaw-profile.json')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live', action='store_true', help='打开只读腕部悬停引导窗口')
    mode.add_argument('--auto', action='store_true', help='配合 --capture 打开实机横向悬停控制窗口')
    mode.add_argument('--pick', action='store_true', help='实机抓取红块，短距离试抬并放回')
    mode.add_argument('--place', action='store_true', help='实机抓取红块，试抬确认后放入本机纸盒')
    parser.add_argument('--front', type=int, default=0)
    parser.add_argument('--side', type=int, default=6)
    args = parser.parse_args()
    if args.capture == (args.session is not None):
        parser.error('请提供已有双视角会话，或使用 --capture 采集新会话')
    if (args.auto or args.pick or args.place) and (not args.capture or args.clear):
        parser.error('实机自动控制需要 --capture 实时双视角定位，不接受旧会话或空板图')
    os.umask(0o077)
    app = QApplication([]) if args.live or args.capture else None
    args.extend = None
    try:
        profile = read_json(args.profile)
        detector = RGBTarget(args.reference, profile)
        if args.capture:
            args.height = False
            args.session = new_session('')
            capture_static(args, app)
        seed = detector.localize(args.session, args.clear)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print('RGB 顶面中心 X、Y、离纸高度 mm', seed['target_xyh_mm'], '各轴跨度', seed['range_mm'])
    if args.live or args.auto or args.pick or args.place:
        seed['source'] = str(args.session.resolve())
        args.session = new_session('place-' if args.place else 'pick-' if args.pick else 'auto-' if args.auto else 'hover-')
        write_json(args.session / 'seed.json', seed)
        write_json(args.session / 'jaw-profile.json', profile)
        print(args.session, flush=True)
        args.height = args.live
        if args.pick or args.place:
            from .pick import PickWindow
            window = PickWindow(args, detector, seed)
        elif args.auto:
            from .auto_hover import AutoHover
            window = AutoHover(args, detector, seed)
        else:
            window = Hover(args, detector, seed['target_xyh_mm'])
        window.show()
        try:
            window.start()
            return app.exec()
        finally:
            if window.running:
                window.finish('已退出悬停试验')


if __name__ == '__main__':
    raise SystemExit(main())
