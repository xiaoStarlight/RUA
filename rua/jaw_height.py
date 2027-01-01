"""Passive SO-101 jaw metrology. All transforms are in metres, board height is -Z."""

from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np

from .handeye import BOARD, JOINT_IDS, SESSIONS, Kinematics, joint_angles, read_json, urdf_origin


HEIGHT_DIR = SESSIONS.parent / 'height'
FINGERS = ('fixed', 'moving')


def transform(t, points):
    return points @ t[:3, :3].T + t[:3, 3]


def mesh_vertices(urdf, root, link, filename):
    """Read only the specified finger visual from the official binary STL bundle."""
    for visual in root.findall(f"link[@name='{link}']/visual"):
        mesh = visual.find('geometry/mesh')
        if mesh is None or Path(mesh.get('filename')).name != filename:
            continue
        path = urdf.parent / mesh.get('filename')
        with path.open('rb') as stream:
            stream.seek(80)
            count = int.from_bytes(stream.read(4), 'little')
            if not count or path.stat().st_size != 84 + count * 50:
                raise ValueError(f'无效的二进制 STL 文件 {path}')
            triangles = np.fromfile(stream, dtype=[('normal', '<3f4'), ('xyz', '<(3,3)f4'), ('attr', '<u2')])
        vertices = np.unique(triangles['xyz'].reshape(-1, 3), axis=0)
        scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
        return transform(urdf_origin(visual), vertices * scale)
    raise ValueError(f'缺少夹指模型 {filename}')


class JawModel:
    def __init__(self, urdf):
        root = ElementTree.parse(urdf)
        frame = root.find("joint[@name='gripper_frame_joint']")
        hinge = root.find("joint[@name='gripper']")
        ee_gripper = np.linalg.inv(urdf_origin(frame))
        self.ee_hinge = ee_gripper @ urdf_origin(hinge)
        self.axis = np.fromstring(hinge.find('axis').get('xyz'), sep=' ')
        self.fixed = transform(ee_gripper, mesh_vertices(urdf, root, 'gripper_link',
                                                       'wrist_roll_follower_so101_v1.stl'))
        self.moving = mesh_vertices(urdf, root, hinge.find('child').get('link'), 'moving_jaw_so101_v1.stl')

    def fingers(self, angle):
        t = self.ee_hinge.copy()
        t[:3, :3] = t[:3, :3] @ cv2.Rodrigues(self.axis * angle)[0]
        return self.fixed, transform(t, self.moving)


def lowest(board_ee, finger):
    # The deepest vertex in the board frame changes with tilt and opening.
    index = np.argmax(finger @ board_ee[2, :3])
    xyz = transform(board_ee, finger[index]) * 1000
    return index, float(-xyz[2]), xyz[:2]


def gripper_angle(profile, raw):
    lo, hi = profile['id1_range']
    if not lo <= raw <= hi:
        raise ValueError(f'ID 1 为 {raw}，超出轮廓拟合范围 {lo}–{hi}，请另做开度标定。')
    return profile['angle_rad'] + (raw - profile['id1_anchor']) * 2 * np.pi / 4096


def projections(points, camera, k, d):
    """Project the lowest vertex and the outer envelope of the distal mesh."""
    xyz = transform(camera, points)
    if xyz[:, 2].min() <= 0:
        raise ValueError('指尖位于相机后方，请换姿态。')
    pixels = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 2)
    return pixels[0], cv2.convexHull(np.rint(pixels[1:]).astype(np.int32))


class HeightEstimator:
    def __init__(self, reference, profile):
        self.profile = profile
        path = Path(profile['calibration'])
        self.cal = cal = read_json(path)
        sessions = [path.parent]
        if cal.get('anchor'):
            sessions.append(path.parent.parent / cal['anchor']['session'])
        if any((s / 'INVALIDATED.txt').exists() for s in sessions):
            raise ValueError('夹指拟合引用了已作废的手眼会话')
        intr = cal['wrist_intrinsics']
        if (cal['mapping'] != JOINT_IDS or cal['board_spec'] != BOARD or
                (intr['width'], intr['height']) != (640, 480) or intr != profile['wrist_intrinsics']):
            raise ValueError('手眼配置与夹指轮廓拟合不匹配')
        self.k, self.d = np.array(intr['K']), np.array(intr['D'])
        self.wrist_ee = np.array(profile['T_wrist_ee'])
        urdf = reference / 'SO101/so101_new_calib_camera.urdf'
        self.arm, self.jaw = Kinematics(urdf), JawModel(urdf)

    def measure(self, lib, spec, wrist, raw):
        angle = gripper_angle(self.profile, raw[0])
        if wrist.n_corners < 6 or cv2.contourArea(cv2.convexHull(wrist.corners_px.astype(np.float32))) < 12000:
            raise ValueError('请让腕部看到至少 6 个分布较开的绿点，可往棋盘中间换个位置。')
        wrist_board, rms = lib.solve_board_pnp(wrist.corners_px, wrist.corner_ids, spec, self.k, self.d)
        if wrist_board is None or not np.isfinite(rms) or rms > 1. or wrist_board[:3, 2] @ wrist_board[:3, 3] <= 0:
            raise ValueError('角点定位不稳定，请保持标定板平整、清晰。')
        board_ee = np.linalg.inv(wrist_board) @ self.wrist_ee
        if board_ee[2, 2] < .5:
            raise ValueError('夹指倾角过大，请让夹爪朝向板面。')
        q = joint_angles(raw) + self.cal['offsets']['dq_rad']
        fk = np.linalg.inv(self.cal['T_base_board']) @ self.arm.fk(q)
        result = dict(motion_enabled=False, wrist_rms_px=rms, T_wrist_board=wrist_board, angle_rad=angle)
        outlines = []
        for name, finger in zip(FINGERS, self.jaw.fingers(angle)):
            index, height, xy = lowest(board_ee, finger)
            tip = finger[index]
            head = np.vstack((tip, finger[finger[:, 2] > finger[:, 2].max() - .018]))
            front_uv, front_line = projections(head, self.wrist_ee, self.k, self.d)
            outlines.append(front_line)
            result[name] = dict(visual_mm=height, xy_mm=xy, fk_mm=lowest(fk, finger)[1],
                                front_px=front_uv)
        result['lowest_mm'] = min(result[name]['visual_mm'] for name in FINGERS)
        result['fk_lowest_mm'] = min(result[name]['fk_mm'] for name in FINGERS)
        return result, outlines
