"""SO-101 hand-eye calibration, using metres and OpenCV optical axes."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np


REFERENCE = Path.home() / 'Downloads/RUA_SO101_手眼标定参考'
SESSIONS = Path.home() / '.local/share/rua/handeye'
JOINT_IDS = {'shoulder_pan': 6, 'shoulder_lift': 5, 'elbow_flex': 4,
             'wrist_flex': 3, 'wrist_roll': 2, 'gripper': 1}
BOARD = dict(squares_x=7, squares_y=5, square_mm=34.0, marker_mm=23.8, aruco_dict='DICT_4X4_50')
FIT_COUNT, CHECK_COUNT = 12, 3


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=lambda v: v.tolist()) + '\n', encoding='utf-8')


def load_solver(reference):
    path = reference / 'deepmind/charuco_lib.py'
    spec = importlib.util.spec_from_file_location('rua_charuco_lib', path)
    lib = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = lib
    spec.loader.exec_module(lib)
    lib.check_cv2_aruco()
    return lib


def check_side(reference, detected):
    """A fixed camera must see the same board corners at the same pixels."""
    common, i, j = np.intersect1d(reference.corner_ids, detected.corner_ids, return_indices=True)
    if len(common) < 6:
        raise ValueError('侧视相机共同角点不足，请移开遮挡')
    distance = np.linalg.norm(reference.corners_px[i] - detected.corners_px[j], axis=1)
    if np.percentile(distance, 90) > 2:
        raise ValueError('标定板或 D455 可能移动，请检查并重新采集')


def distinct(raw, saved):
    # Opening the jaw cannot change a wrist camera's extrinsics.
    return all(np.max(np.abs(np.subtract(raw[1:], old[1:]))) >= 45 for old in saved)


def stable_window(history, front_time, side_time=None):
    if len(history) < 4:
        return False
    start, end = history[0]['time'], history[-1]['time']
    times = [front_time] if side_time is None else [front_time, side_time]
    gaps = np.diff([x['time'] for x in history])
    return (0.75 <= end - start <= 1.6 and 0 < gaps.min() and gaps.max() < .5
            and all(x['stationary'] for x in history)
            and np.max(np.ptp([x['raw'] for x in history], axis=0)) <= 3
            and start + .3 < min(times) <= max(times) < end
            and end - min(times) < .3 and max(times) - min(times) <= .15)


def joint_angles(raw):
    """Nominal STS zero and scale. The gripper is outside the rigid camera chain."""
    ticks = np.array([raw[i-1] for name, i in JOINT_IDS.items() if name != 'gripper'])
    return (ticks - 2048.) * (2 * np.pi / 4096)


def urdf_origin(element):
    origin = element.find('origin')
    t = np.eye(4)
    t[:3, 3] = np.fromstring(origin.get('xyz'), sep=' ')
    rpy = np.fromstring(origin.get('rpy'), sep=' ')
    for axis, angle in zip(np.eye(3)[::-1], rpy[::-1]):
        t[:3, :3] = t[:3, :3] @ cv2.Rodrigues(axis * angle)[0]
    return t


class Kinematics:
    def __init__(self, urdf):
        children = {j.find('child').get('link'): j for j in ElementTree.parse(urdf).findall('joint')}
        self.chain = []
        frame = 'gripper_frame_link'
        while frame != 'base_link':
            joint = children.pop(frame)
            t = urdf_origin(joint)
            name = None
            if joint.get('type') != 'fixed':
                if joint.get('type') != 'revolute' or joint.find('axis').get('xyz') != '0 0 1':
                    raise ValueError('当前仅支持 SO-101 的 Z 轴转动关节')
                name = joint.get('name')
            self.chain.insert(0, (name, t))
            frame = joint.find('parent').get('link')
        if [name for name, _ in self.chain if name] != list(JOINT_IDS)[:-1]:
            raise ValueError('URDF 与本机的关节链不匹配')

    def fk(self, q):
        t = np.eye(4)
        angles = iter(q)
        for name, origin in self.chain:
            t = t @ origin
            if name:
                theta = next(angles)
                c, s = np.cos(theta), np.sin(theta)
                t[:3, :3] = t[:3, :3] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return t


def side_rays(det, meta):
    """Unproject with the device model, including inverse Brown distortion."""
    import pyrealsense2 as rs

    intr = meta['intrinsics']
    k = rs.intrinsics()
    k.width, k.height = meta['width'], meta['height']
    k.fx, k.fy, k.ppx, k.ppy = intr['fx'], intr['fy'], intr['cx'], intr['cy']
    k.coeffs = intr['coeffs']
    k.model = getattr(rs.distortion, intr['model'].split('.')[-1])
    return np.array([rs.rs2_deproject_pixel_to_point(k, p.tolist(), 1.) for p in det.corners_px])


def side_pose(lib, spec, det, meta):
    rays = side_rays(det, meta)
    t, rms = lib.solve_board_pnp(rays[:, :2].copy(), det.corner_ids, spec, np.eye(3), np.zeros(5))
    if t is None:
        raise ValueError('D455 无法解算板位姿')
    intr = meta['intrinsics']
    return t, rms * (intr['fx'] + intr['fy']) / 2


def corner_depths(det, depth, scale):
    if depth is None or depth.shape != (480, 640) or depth.dtype != np.uint16:
        raise ValueError('需要 D455 对齐的原始 16 位深度图')
    for u, v in np.rint(det.corners_px).astype(int):
        patch = depth[max(v-2, 0):v+3, max(u-2, 0):u+3]
        valid = patch[(patch != 0) & (patch != 65535)]
        yield float(np.median(valid) * scale) if len(valid) >= 5 else None


def depth_check(spec, det, pose, depth, scale):
    """Check registered depth against RGB PnP without using it to fit the board."""
    obj = spec.corner_obj_points()[det.corner_ids]
    z_mm = (obj @ pose[2, :3] + pose[2, 3]) * 1000
    residuals = [z - predicted for z, predicted in zip(corner_depths(det, depth, scale), z_mm)
                 if z is not None]
    error = float(np.median(residuals)) if residuals else None
    return dict(n=len(residuals), median_bias_mm=error,
                consistent=len(residuals) >= 6 and np.median(np.abs(residuals)) <= 4.)


def validate_plane(lib, spec, view, wrist, k, dist, side_board, fk_board_wrist):
    """Cross-camera check on the table plane, excluding each query corner from PnP."""
    meta = read_json(view / 'sample.json')['side']
    side = lib.detect_charuco(cv2.imread(str(view / 'side.png')), spec)
    depth = cv2.imread(str(view / 'depth.png'), cv2.IMREAD_UNCHANGED)
    measured = {i: ray * z for i, ray, z in zip(side.corner_ids, side_rays(side, meta),
                                                corner_depths(side, depth, meta['scale_mm'])) if z is not None}
    rays = cv2.undistortPoints(wrist.corners_px.reshape(-1, 1, 2), k, dist).reshape(-1, 2)
    results = []
    for i, cid in enumerate(wrist.corner_ids):
        if cid not in measured:
            continue
        keep = wrist.corner_ids != cid
        pose, _ = lib.solve_board_pnp(wrist.corners_px[keep], wrist.corner_ids[keep], spec, k, dist)
        if pose is None:
            continue
        row = {'corner': int(cid)}
        for name, board_wrist in [('visual_mm', lib.invert_se3(pose)), ('fk_mm', fk_board_wrist)]:
            origin = board_wrist[:3, 3]
            ray = board_wrist[:3, :3] @ np.r_[rays[i], 1.]
            if abs(ray[2]) < 1e-6 or -origin[2] / ray[2] <= 0:
                raise ValueError('目标平面不在腕部相机视野前方')
            hit = origin - ray * origin[2] / ray[2]
            predicted = (side_board[:3, :3] @ hit + side_board[:3, 3]) * 1000
            row[name] = float(np.linalg.norm(predicted - measured[cid]))
        results.append(row)
    return results


def evaluate(lib, spec, det, robot, camera, board, k, dist):
    predicted = lib.invert_se3(robot @ camera) @ board
    xyz = spec.corner_obj_points()[det.corner_ids]
    rv, tv = lib.rvec_tvec_from_se3(predicted)
    pixels = cv2.projectPoints(xyz, rv, tv, k, dist)[0].reshape(-1, 2)
    observed = robot @ camera @ det.t_cam_board
    mm, deg = lib.pose_delta_mm_deg(observed, board)
    delta = (observed - board)[:3]
    error = np.linalg.norm(xyz @ delta[:, :3].T + delta[:, 3], axis=1) * 1000
    return dict(origin_mm=mm, rotation_deg=deg, mean_corner_mm=float(error.mean()),
                max_corner_mm=float(error.max()),
                reprojection_px=float(np.sqrt(np.mean(np.sum((pixels - det.corners_px)**2, axis=1)))))


def read_views(session, lib, spec):
    if (session / 'INVALIDATED.txt').exists():
        raise ValueError('此会话已作废，不能用于手眼标定')
    info = read_json(session / 'session.json')
    if info['mapping'] != JOINT_IDS or info['board'] != BOARD:
        raise ValueError('本次采集的标定板或舵机映射不匹配')
    saved, wrists, sides, checks = [], [], [], []
    fixed = None
    for view in sorted(session.glob('view-*')):
        data = read_json(view / 'sample.json')
        if not stable_window(data['history'], data['wrist_time'], data['side']['captured_at']):
            raise ValueError(f'{view.name} 图像与静止回读不匹配')
        raw = np.median([h['raw'] for h in data['history']], axis=0)
        if not distinct(raw, saved):
            raise ValueError(f'{view.name} 姿态重复')
        saved.append(raw)
        w, s = [lib.detect_charuco(cv2.imread(str(view / f'{cam}.png')), spec)
                for cam in ('front', 'side')]
        if min(w.n_corners, s.n_corners) < 8:
            raise ValueError(f'{view.name} 角点不足')
        if fixed is None:
            fixed = s
        check_side(fixed, s)
        wrists.append(w)
        pose, rms = side_pose(lib, spec, s, data['side'])
        sides.append(pose)
        depth = cv2.imread(str(view / 'depth.png'), cv2.IMREAD_UNCHANGED)
        checks.append(dict(view=view.name, side_rms_px=rms,
                           **depth_check(spec, s, pose, depth, data['side']['scale_mm'])))
    return np.array([joint_angles(x) for x in saved]), wrists, sides, checks


def fit_intrinsics(lib, spec, training):
    # Finger edges can attract a ChArUco corner refinement. Always refit with
    # the remaining corners before judging the second-worst residual.
    intr = lib.calibrate_intrinsics_from_detections(training, spec, (640, 480))
    k, d = intr['K'], intr['D']
    rejected = []
    for i, det in enumerate(training, 1):
        while True:
            pose, _ = lib.solve_board_pnp(det.corners_px, det.corner_ids, spec, k, d)
            if pose is None:
                raise ValueError(f'第 {i} 组无法解算腕部位姿')
            rv, tv = lib.rvec_tvec_from_se3(pose)
            px = cv2.projectPoints(spec.corner_obj_points()[det.corner_ids], rv, tv, k, d)[0]
            residuals = np.linalg.norm(px.reshape(-1, 2) - det.corners_px, axis=1)
            worst = residuals.argmax()
            if residuals[worst] <= 2.0:
                break
            if det.n_corners <= 8:
                raise ValueError(f'第 {i} 组有效角点不足，请复核遮挡')
            rejected.append(dict(view=i, corner=int(det.corner_ids[worst]), error_px=float(residuals[worst])))
            det.corner_ids = np.delete(det.corner_ids, worst)
            det.corners_px = np.delete(det.corners_px, worst, axis=0)
    if rejected:
        intr = lib.calibrate_intrinsics_from_detections(training, spec, (640, 480))
    intr['rejected_corners'] = rejected
    return intr


def refine_two_sessions(lib, spec, k, d, camera, anchor_board, datasets):
    """Share only the rigid hand-eye transform. Boards have independent poses."""
    poses, views = datasets[1]
    board = lib.average_se3([p @ camera @ v.t_cam_board for p, v in zip(poses, views)])
    points = spec.corner_obj_points()

    def errors(x):
        residuals = []
        for idx, ((poses, views), origin) in enumerate(zip(datasets, (anchor_board, board))):
            dx = np.r_[x[:6], x[6+idx*6:12+idx*6]]
            residuals.append(lib._hand_eye_residuals(dx, poses, views, points, k, d, camera, origin))
        return np.concatenate(residuals)

    dx = lib._gauss_newton_lm(errors, np.zeros(18))
    return camera @ lib.se3_exp(dx[:6]), anchor_board @ lib.se3_exp(dx[6:12]), board @ lib.se3_exp(dx[12:])


def solve(session, reference, anchor=None):
    lib = load_solver(reference)
    spec = lib.CharucoBoardSpec(**BOARD)
    robot = Kinematics(reference / 'SO101/so101_new_calib_camera.urdf')
    q, views, sides, checks = read_views(session, lib, spec)
    n = len(views) - CHECK_COUNT
    if n < FIT_COUNT:
        raise ValueError(f'现有 {len(views)} 组，还需 {FIT_COUNT - n} 组')
    aq, av = q, views
    if anchor is not None:
        if anchor.resolve() == session.resolve():
            raise ValueError('辅助会话与当前会话相同')
        aq, av, _, _ = read_views(anchor, lib, spec)
        if len(av) < FIT_COUNT + CHECK_COUNT:
            raise ValueError('辅助会话姿态数不足')
        def timestamps(folder):
            return {read_json(f)['wrist_time'] for f in folder.glob('view-*/sample.json')}
        if timestamps(anchor) & timestamps(session):
            raise ValueError('两个会话包含重复样本')
    an = len(av) - CHECK_COUNT
    training = av[:an] + (views[:n] if anchor is not None else [])
    intr = fit_intrinsics(lib, spec, training)
    k, d = intr['K'], intr['D']
    for det in (av + views if anchor is not None else views):
        det.t_cam_board, det.reproj_rmse_px = lib.solve_board_pnp(det.corners_px, det.corner_ids, spec, k, d)
        if det.t_cam_board is None:
            raise ValueError('腕部相机无法解算板位姿')
    transforms = [robot.fk(x) for x in aq[:an]]
    for poses in (transforms, [v.t_cam_board for v in av[:an]]):
        turns = [cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])[0].ravel() for a, b in combinations(poses, 2)]
        values = np.linalg.svd(turns, compute_uv=False)
        if values[1] < max(np.deg2rad(10), .08 * values[0]):
            raise ValueError('转角集中在单轴，需补采不同方向的倾斜姿态')
    fit = lib.solve_eye_in_hand(transforms, av[:an], spec, k, d)
    camera, board = fit['T_ee_cam'], fit['T_base_board']
    offsets = lib.solve_joint_zero_offsets(robot.fk, aq[:an], av[:an], spec, k, d, camera, board)
    if offsets['accepted']:
        camera, board = offsets.pop('T_ee_cam'), offsets.pop('T_base_board')
    anchor_report = None
    if anchor is not None:
        datasets = [([robot.fk(x + offsets['dq_rad']) for x in angles], dets)
                    for angles, dets in ((aq[:an], av[:an]), (q[:n], views[:n]))]
        camera, anchor_board, board = refine_two_sessions(lib, spec, k, d, camera, board, datasets)
        anchor_report = dict(session=anchor.name, fit_count=an, T_base_board=anchor_board,
                             holdout=[evaluate(lib, spec, det, robot.fk(x + offsets['dq_rad']), camera,
                                               anchor_board, k, d) for det, x in zip(av[an:], aq[an:])])
    metrics = [evaluate(lib, spec, det, robot.fk(x + offsets['dq_rad']), camera, board, k, d)
               for det, x in zip(views, q)]
    side = lib.solve_world_camera(sides[:n], board)
    for pose, check in zip(sides, checks):
        mm, deg = lib.pose_delta_mm_deg(pose, side['T_cam_board'])
        check.update(board_origin_mm=mm, board_rotation_deg=deg)
    for i in range(n, len(views)):
        if checks[i]['consistent']:
            fk_board_wrist = lib.invert_se3(board) @ robot.fk(q[i] + offsets['dq_rad']) @ camera
            checks[i]['plane'] = validate_plane(lib, spec, session / checks[i]['view'], views[i],
                                                k, d, side['T_cam_board'], fk_board_wrist)
    adjusted = lib.check_kinematics_consistency([robot.fk(x + offsets['dq_rad']) for x in q[:n]],
                                               [det.t_cam_board for det in views[:n]])
    return dict(status='diagnostic', motion_enabled=False, mapping=JOINT_IDS, units='m, rad',
                counts_per_turn=4096, nominal_zero_raw=2048, board_spec=BOARD,
                session=session.name, anchor=anchor_report, fit_count=n, holdout_count=CHECK_COUNT,
                wrist_intrinsics=intr,
                T_ee_wrist=camera, T_base_board=board, T_base_D455=side['T_base_cam'],
                T_D455_board=side['T_cam_board'], side_checks=checks,
                tabletop=lib.solve_tabletop_plane(board), initial_kinematics_gate=fit['kinematics_gate'],
                kinematics_gate=adjusted, roll_deg_from_first=np.rad2deg(q[:, -1] - q[0, -1]),
                initial_inliers=fit['inlier_indices'], offsets=offsets,
                training=metrics[:n], holdout=metrics[n:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--anchor', type=Path, help='腕部相机安装未变且姿态充分的独立辅助会话')
    args = parser.parse_args()
    try:
        result = solve(args.session, args.reference, args.anchor)
    except ValueError as exc:
        parser.error(str(exc))
    write_json(args.session / ('joint-diagnostic.json' if args.anchor else 'diagnostic.json'), result)
    print('拟合 / 留出', result['fit_count'], result['holdout_count'])
    print('运动学一致性', result['kinematics_gate'])
    print('零位修正', result['offsets']['reason'])
    print('桌面', result['tabletop'])
    for i, metric in enumerate(result['holdout'], 1):
        print(f'留出 {i}', {key: round(value, 3) for key, value in metric.items()})
    plane = [p for check in result['side_checks'] for p in check.get('plane', [])]
    if plane:
        for key in ('fk_mm', 'visual_mm'):
            values = [p[key] for p in plane]
            print(f'板面跨相机 {key}，{len(values)} 点，平均 {np.mean(values):.2f}，最大 {max(values):.2f}')


if __name__ == '__main__':
    main()
