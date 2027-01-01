"""Bounded, stop-and-observe SO-101 hover corrections. No hardware I/O."""

from __future__ import annotations

import numpy as np

from .handeye import joint_angles
from .jaw_height import transform


MAX_TICKS = 26
MAX_STEPS = 30
MAX_LIFT_STEPS = 22
LIFT_CLEARANCE_MM = 55.
TOLERANCE_MM = 5.
ELBOW_STEP = 10
ELBOW_BUDGET = 40


def tracking_ok(goals, raw, *, carrying=False):
    # The loaded elbow has a measured positive stationary error of 33 counts.
    return all(-30 <= pos-goal <= (44 if carrying and sid in (4, 5) else ELBOW_BUDGET if sid == 4 else 30)
               for sid, (goal, pos) in enumerate(zip(goals, raw, strict=True), 1))


def check_positions(raw, limits):
    if len(raw) != 6:
        raise ValueError('需要六轴完整读数')
    for sid, pos in enumerate(raw, 1):
        bound = limits[sid]
        if not (bound.get('configured') and isinstance(pos, (int, np.integer)) and
                0 <= bound['min'] <= pos <= bound['max'] <= 4095):
            if not bound.get('configured'):
                raise ValueError(f'ID {sid} 限位未设置')
            raise ValueError(f"ID {sid} 位置 {pos} 超出限位 {bound['min']}–{bound['max']}")


def error_mm(view):
    return max(view['error_mm'], view['seed_error_mm'])


def feedback_ready(history, wrist_time, side_time):
    """Use new imagery between two stopped readbacks, never a moving or pre-step frame."""
    if len(history) < 2:
        return False
    a, b = history[-2], history[-1]
    return (a['stationary'] and b['stationary'] and a['goals'] == b['goals'] and
            np.max(np.abs(np.subtract(a['raw'], b['raw']))) <= 2 and
            b['time'] - .3 < a['time'] < min(wrist_time, side_time) <= max(wrist_time, side_time) < b['time']
            and abs(wrist_time - side_time) <= .15)


def check_view(view, limits, *, initial=False, lifting=False):
    raw = view['raw']
    check_positions(raw, limits)
    if not 1720 <= raw[0] <= 1820:
        raise ValueError('夹爪开度需在 1720–1820 之间')
    fields = ('edge_fraction', 'tilt_deg', 'error_mm', 'seed_error_mm', 'target_shift_mm',
              'clearance_mm', 'delta_xy_mm', 'pad_midpoint_xy_mm', 'pad_ee_m',
              'T_wrist_board', 'ibvs_pad_mm_s')
    if not all(np.isfinite(view[key]).all() for key in fields):
        raise ValueError('视觉计算结果无效')
    if min(view['edge_fraction']) < .55 or view['tilt_deg'] > 35:
        raise ValueError('请让夹爪朝下，两指轮廓保持清晰')
    if lifting and (view['delta_xy_mm'][1] > -45 or abs(view['delta_xy_mm'][0]) > 25):
        raise ValueError('低位起步要求夹爪在红块靠底座一侧，横向留出至少 45 mm')
    minimum = 12 if lifting else (50 if initial else 40)
    if not minimum <= view['clearance_mm'] <= 100:
        raise ValueError('请让指尖距块顶约 60–80 mm')
    if view['target_shift_mm'] > 3 or error_mm(view) > 82:
        raise ValueError('红块位置变化或超出本次悬停范围')


def check_progress(first, previous, view, plan):
    """Let the next frame correct backlash. Stop on gross unexpected motion."""
    observed = np.subtract(view['pad_midpoint_xy_mm'], previous['pad_midpoint_xy_mm'])
    rise = view['clearance_mm'] - previous['clearance_mm']
    if np.linalg.norm(observed) > 10 or rise < -5 or rise > 10:
        raise ValueError('实测位移突变')
    if plan['phase'] in ('lift', 'elbow'):
        drift = np.subtract(view['pad_midpoint_xy_mm'], first['pad_midpoint_xy_mm'])
        if view['clearance_mm'] < first['clearance_mm']-3 or np.linalg.norm(drift) > 15:
            raise ValueError('抬升期间夹爪下降或横向漂移过大')
    elif error_mm(view) > error_mm(previous) + 5:
        raise ValueError('明显远离红块')


def correction(est, view, goals, limits, index, *, lifting=False, elbow=False):
    """Use the local FK differential, anchored at the current visual EE pose.

    Each column is mm per encoder count. IDs 3, 4 and 5 have parallel
    pitch axes, so keeping their sum constant preserves tool pitch. ID 6
    supplies pan. The gripper and tool roll keep their existing setpoints.
    """
    check_view(view, limits, lifting=lifting)
    check_positions(goals, limits)
    if lifting and view['clearance_mm'] >= LIFT_CLEARANCE_MM:
        raise ValueError('已达到抬升高度')
    if not lifting and error_mm(view) <= TOLERANCE_MM:
        return None
    if not 0 <= index < (MAX_LIFT_STEPS if lifting else MAX_STEPS):
        raise ValueError('已达到本次悬停步数上限')
    raw = np.array(view['raw'])
    if not tracking_ok(goals, raw):
        raise ValueError('实际关节位置偏离保持目标')
    delta = np.asarray(view['delta_xy_mm'])
    distance = 2.8 if index == 0 else 4.
    if lifting:
        direction = np.array([0., 0., -1.])  # Board -Z is up.
    else:
        velocity = np.asarray(view['ibvs_pad_mm_s'])[:2]
        speed = np.linalg.norm(velocity)
        if speed < .1 or velocity @ delta < .95 * speed * np.linalg.norm(delta):
            raise ValueError('图像伺服方向与板面定位不一致')
        # Add a gentle upward correction if gravity reduces hover clearance.
        up = np.clip((50. - view['clearance_mm']) * .1, 0., .6)
        direction = np.r_[velocity / speed, -up]
        direction /= np.linalg.norm(direction)
        distance = min(distance, .8 * np.linalg.norm(delta), speed)
    offsets = est.cal['offsets']['dq_rad']
    visual = np.linalg.inv(view['T_wrist_board']) @ est.wrist_ee
    board_base = visual @ np.linalg.inv(est.arm.fk(joint_angles(raw) + offsets))
    pad = np.asarray(view['pad_ee_m'])

    def position(q):
        return transform(board_base @ est.arm.fk(joint_angles(q) + offsets), pad) * 1000

    if elbow:
        # Take up gravity load before adding the wrist's downward component.
        # A step must point upward even if it is transmitted in full.
        if not lifting or (index+1) * ELBOW_STEP > ELBOW_BUDGET:
            raise ValueError('未确认肘部起抬，停止加载')
        increment = np.array([0, 0, 0, -ELBOW_STEP, 0, 0])
        targets = (goals + increment).tolist()
        check_positions(targets, limits)
        check_positions(raw + increment, limits)
        predicted = position(raw+increment) - position(raw)
        if not (-4 <= predicted[2] <= -1 and np.linalg.norm(predicted[:2]) <= 3):
            raise ValueError('当前位置不适合肘部起抬')
        return dict(phase='elbow', targets=targets, increment=increment.tolist(), predicted_mm=predicted.tolist())

    # Eliminate ID 3 from the solve so integer rounding also preserves pitch.
    axes = np.array([[0, 0, -1, 1, 0, 0], [0, 0, -1, 0, 1, 0], [0, 0, 0, 0, 0, 1]])
    jacobian = np.column_stack([(position(raw+a)-position(raw-a))/2 for a in axes])
    if np.linalg.cond(jacobian) > 20:
        raise ValueError('姿态接近运动学奇异点')
    counts = np.linalg.solve(jacobian, direction * distance)
    counts *= min(1., (MAX_TICKS-1) / np.max(np.abs(counts @ axes)))
    if counts[0] < 0:
        # Leave room for the measured elbow offset within the 48-count cap.
        counts *= min(1., (46 - (raw[3] - goals[3])) / -counts[0])
    increment = np.rint(counts).astype(int) @ axes
    # Preserve the holding offset under gravity. Adding a delta to the raw
    # position instead would accumulate the servo's steady-state error.
    targets = (goals + increment).tolist()
    check_positions(targets, limits)
    check_positions(raw + increment, limits)
    predicted = position(raw + increment) - position(raw)
    if (np.max(np.abs(increment)) > MAX_TICKS or np.max(np.abs(targets - raw)) > 48 or
            np.linalg.norm(predicted) > distance + .4 or predicted @ direction < .8 or
            np.linalg.norm(np.cross(predicted, direction)) > .6 or
            (not lifting and np.linalg.norm(delta-predicted[:2]) >= np.linalg.norm(delta))):
        raise ValueError('本步关节变化或预计位移不满足悬停约束')
    return dict(phase='lift' if lifting else 'align', targets=targets,
                increment=increment.tolist(), predicted_mm=predicted.tolist(),
                jacobian_mm_per_count=jacobian.tolist())
