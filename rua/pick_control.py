"""Feedback control for a small red cube. Board -Z points upward, distances in mm."""

from __future__ import annotations

import numpy as np

from .handeye import joint_angles
from .hover_control import ELBOW_STEP, MAX_TICKS, check_positions, tracking_ok
from .jaw_height import transform


def reversal_step(raw, goals, lifting):
    """Take up measured direction-dependent play before moving the wrist."""
    # On this arm, pos - goal changed from about [0, 2] descending to
    # [26, 22] lifting (elbow, shoulder). Stop short of the observed extremes.
    lag = np.subtract(raw[3:5], goals[3:5])
    change = np.clip(lag - [21, 17], -5, 0) if lifting else np.clip(lag - [7, 6], 0, 5)
    return np.array([0, 0, 0, *change, 0])


def local_step(est, view, goals, limits, phase, displacement=None, pitch_ticks=0):
    """Solve the XYZ displacement at the observed pad with a prescribed pitch change."""
    raw = np.array(view['raw'])
    offsets = est.cal['offsets']['dq_rad']
    ee = np.linalg.inv(view['T_wrist_board']) @ est.wrist_ee
    board_base = ee @ np.linalg.inv(est.arm.fk(joint_angles(raw) + offsets))

    def point(q):
        t = board_base @ est.arm.fk(joint_angles(q) + offsets)
        return transform(t, np.asarray(view['pad_ee_m'])) * 1000

    if phase == 'elbow':
        inc = np.array([0, 0, 0, -ELBOW_STEP, 0, 0])
    elif phase in ('prelift', 'prelower'):
        inc = reversal_step(raw, goals, phase == 'prelift')
    else:
        # ID 3 follows the requested pitch minus the ID 4 and 5 increments.
        axes = np.array([[0, 0, -1, 1, 0, 0], [0, 0, -1, 0, 1, 0], [0, 0, 0, 0, 0, 1]])
        jac = np.column_stack([(point(raw+a)-point(raw-a))/2 for a in axes])
        if np.linalg.cond(jac) > 20:
            raise ValueError('当前姿态无法稳定求解逆运动学')
        offset = np.array([0, 0, 1, 0, 0, 0])
        wrist = (point(raw+offset)-point(raw-offset))/2
        counts = np.linalg.solve(jac, displacement - wrist*pitch_ticks)
        dq = counts @ axes + pitch_ticks*offset
        scale = min(1., (MAX_TICKS-1) / max(1., np.max(np.abs(dq))))
        for error, change in zip(goals-raw, dq):
            if abs(change) > .01:
                scale = min(scale, (46 - np.sign(change)*error) / abs(change))
        inc = np.rint(counts*scale).astype(int) @ axes + round(pitch_ticks*scale)*offset
    targets = (goals+inc).tolist()
    check_positions(raw+inc, limits)
    check_positions(targets, limits)
    predicted = point(raw+inc)-point(raw)
    if (not 0 < np.max(np.abs(inc)) <= MAX_TICKS or np.max(np.abs(targets-raw)) > 48 or
            not np.isfinite(predicted).all() or np.linalg.norm(predicted) > 4.8 or
            (phase == 'elbow' and predicted[2] > -1) or
            min(view['visual_heights_mm']) - predicted[2] < 7.):
        raise ValueError('预计步长或指尖高度超出试抓范围')
    return dict(phase=phase, targets=targets, increment=inc.tolist(), predicted_mm=predicted.tolist())


def limited(vector, maximum):
    return vector * min(1., maximum / max(np.linalg.norm(vector), 1e-6))


def load_magnitude(servo):
    # STS load bit 10 is direction, bits 0..9 contain magnitude.
    return servo['load'] & 1023


class PickController:
    """One cycle: lift clear, approach, descend, pinch, test, set back and retract."""

    def __init__(self, est, target, limits, box=None):
        self.est = est
        self.target = np.array(target)
        self.limits = limits
        self.box = box
        self.transferring = False
        self.placed = False
        self.inside = []
        self.release_area = 0.
        self.phase = 'start'
        self.count = 0
        self.total = 0
        self.confirmed = False
        self.returned = False
        self.reason = '未检测到可靠夹持'
        self.probes = []
        self.return_probes = []
        self.grip = None
        self.previous = None
        self.still = 0
        self.reversing = False

    def enter(self, phase):
        self.phase = phase
        self.count = 0
        self.still = 0
        self.reversing = phase in ('trial', 'lower', 'place', 'retreat')

    def check(self, view, state):
        raw = state['raw']
        check_positions(raw, self.limits)
        if state['goals'] is not None and not tracking_ok(state['goals'], raw, carrying=self.transferring):
            raise ValueError('舵机未能跟随目标')
        if not np.isfinite(np.r_[view['visual_heights_mm'], view['tilt_deg'], view['gap_mm'], view['clearance_mm'],
                                 view['pad_midpoint_xy_mm'], view['edge_fraction']]).all():
            raise ValueError('视觉数据无效')
        max_tilt = 51 if self.phase in ('start', 'prepare', 'elbow', 'approach') and view['clearance_mm'] >= 45 else 46
        if min(view['visual_heights_mm']) < 6 or view['tilt_deg'] > max_tilt:
            raise ValueError('指尖高度或姿态异常')
        if self.phase in ('start', 'prepare'):
            if not 1630 <= raw[0] <= 1820 or min(view['edge_fraction']) < .45:
                raise ValueError('请确保夹爪开度在试验范围内，两指轮廓清晰')
            if not 12 <= view['clearance_mm'] <= 100 or view['error_mm'] > 85:
                raise ValueError('起始位置超出试抓范围')
            if view['clearance_mm'] < 35 and view['delta_xy_mm'][1] > -40:
                raise ValueError('低位起步时夹爪离红块太近')
        if self.previous is not None:
            change = view['clearance_mm'] - self.previous['clearance_mm']
            if abs(change) > 10 or (self.phase == 'down' and view['clearance_mm'] < 20 and change < -6):
                raise ValueError('夹爪高度突变')
            if self.phase in ('approach', 'down', 'trial', 'lower', 'raise_block', 'carry', 'place', 'retreat'):
                shift = np.subtract(view['pad_midpoint_xy_mm'], self.previous['pad_midpoint_xy_mm'])
                if np.linalg.norm(shift) > 10:
                    raise ValueError('夹爪横向位移突变')
                turn = view['tilt_deg'] - self.previous['tilt_deg']
                self.still = self.still + 1 if not self.reversing and np.linalg.norm(np.r_[shift, change, turn]) < .45 else 0
                if self.still >= 3:
                    raise ValueError('连续三步未观察到夹爪移动')

    def plan(self, view, state):
        self.check(view, state)
        self.previous = view
        goals = state['goals']
        raw = state['raw']
        height = min(view['visual_heights_mm'])
        gap = view['clearance_mm']
        # The moving finger closes towards the fixed finger. Allow a smaller
        # margin on the fixed side to limit sideways travel on contact.
        ee = np.linalg.inv(view['T_wrist_board']) @ self.est.wrist_ee
        jaw = ee[:2, 0] / np.linalg.norm(ee[:2, 0])
        along = np.array([-jaw[1], jaw[0]])
        fixed = ee[:2, 3] * 1000
        to_fixed = fixed - self.target[:2]
        width = self.target[2]
        cross = float(to_fixed @ jaw)
        longitudinal = float(to_fixed @ along)
        delta = self.target[:2] + jaw * (width/2 + 3.6) - fixed
        view.update(fixed_offset_mm=cross, along_offset_mm=longitudinal, grasp_delta_mm=delta)
        servo = state['telemetry'][0]

        def arm(move, pitch=0):
            self.count += 1
            self.total += 1
            return local_step(self.est, view, goals, self.limits, self.phase,
                              limited(np.asarray(move, dtype=float), 4.), pitch)

        def finger(tick):
            targets = [tick, *goals[1:]]
            check_positions(targets, self.limits)
            self.count += 1
            self.total += 1
            return dict(phase=self.phase, targets=targets, increment=np.subtract(targets, goals).tolist())

        def vertical(dz, anchor):
            # Reverse the elbow/shoulder load gradually. As soon as the camera
            # sees motion, resume XYZ feedback about the actual contact point.
            if self.reversing:
                if self.count == 0:
                    self.reversal_height = height
                up = dz < 0
                if (self.count < 5 and abs(height-self.reversal_height) < 1.2 and
                        np.linalg.norm(fixed-anchor) < 3. and np.any(reversal_step(raw, goals, up))):
                    self.count += 1
                    self.total += 1
                    return local_step(self.est, view, goals, self.limits, 'prelift' if up else 'prelower')
                self.reversing = False
                self.count = 0
            xy = limited((anchor-fixed)*.7, 2.)
            return arm(np.r_[xy, dz])

        if self.phase == 'start':
            self.open_goal = goals[0] if goals[0] >= 1760 else 1790
            self.enter('prepare')
        if self.phase == 'prepare':
            if goals[0] < self.open_goal:
                return finger(min(self.open_goal, goals[0]+16))
            if view['gap_mm'] < 34:
                raise ValueError('未能确认初始开度')
            self.start_height, self.start_elbow = height, raw[3]
            self.enter('elbow' if gap < 50 else 'approach')
        if self.phase == 'elbow':
            if self.start_elbow-raw[3] >= 3 and height-self.start_height >= .8:
                self.enter('approach')
            elif self.count >= 4 or height < self.start_height - 3:
                raise ValueError('肘部未能正常抬起')
            else:
                return arm([0., 0., -3.])
        if self.phase == 'approach':
            if self.count >= 75:
                raise ValueError('靠近红块时未收敛')
            # Correct the tool angle while the fingers are above the block.
            pitch = int(np.clip(round((view['tilt_deg']-16)*6), 0, 16))
            if gap >= 47 and view['tilt_deg'] < 20 and np.linalg.norm(delta) <= 3.:
                self.enter('down')
            else:
                xy = limited(delta*.8, 3.8) if gap >= 48 else np.zeros(2)
                up = np.clip((55-gap)*.7, 0., 4.)
                return arm(np.r_[xy, -up], pitch)
        if self.phase == 'down':
            if self.count >= 40 or view['tilt_deg'] > 25:
                raise ValueError('下探姿态未收敛')
            # Protect both sides of the block as the fingertips pass its top.
            between = (width/2 + .8 < cross < view['gap_mm']-width/2-1 and abs(longitudinal) < 6)
            if gap < 0 and not between:
                raise ValueError('红块已偏离两指之间')
            if height <= 12.5 and between:
                self.enter('close')
            else:
                dz = min(4. if gap > 10 else 2.4, max(0., height-10.5))
                if gap < 9 and not between:
                    dz = 0.
                xy = limited(delta*.8, 2.5) if gap >= 1 else np.zeros(2)
                return arm(np.r_[xy, dz])
        if self.phase == 'close':
            error = raw[0] - goals[0]
            load = load_magnitude(servo)
            contact = error >= 12 and (load >= 50 or abs(servo['current']) >= 3)
            if load > 170 or abs(servo['current']) > 20:
                self.reason = '夹爪负载偏高，已取消试抬'
                self.enter('open')
            elif contact and 1640 <= raw[0] <= 1700 and 21 <= view['gap_mm'] <= 30:
                if self.box and error < 16 and load < 90 and goals[0] > 1630:
                    return finger(max(1630, goals[0]-6))
                self.grip = dict(raw=raw[0], height=height, fixed=fixed, load=load, error=error)
                self.enter('trial')
            elif contact or goals[0] <= 1630:
                self.enter('open')
            else:
                return finger(max(1630, goals[0] - (16 if goals[0] > 1690 else 8)))
        if self.phase == 'trial':
            rise = height - self.grip['height']
            if (raw[0] < self.grip['raw']-9 or load_magnitude(servo) > 200 or
                    np.linalg.norm(fixed-self.grip['fixed']) > 7 or self.count >= 10):
                self.reason = '试抬期间夹持状态变化'
                self.enter('lower')
            elif rise >= 12:
                self.enter('verify')
            else:
                return vertical(-min(3.5, 14.-rise), self.grip['fixed'])
        if self.phase == 'verify':
            self.probes.append(view['red_height_mm'])
            if len(self.probes) < 3:
                return None
            gains = [h-self.target[2] for h in self.probes if h is not None]
            rise = height-self.grip['height']
            matching = sum(g >= 7 and abs(g-rise) <= 5 for g in gains)
            self.confirmed = matching >= 2 and raw[0] >= self.grip['raw']-9
            self.reason = '固定相机确认红块抬起' if self.confirmed else '固定相机未能确认红块抬起'
            self.transferring = self.confirmed and self.box is not None
            self.enter('raise_block' if self.transferring else 'lower')
        if self.phase in ('raise_block', 'carry', 'place'):
            if (raw[0] < self.grip['raw']-10 or load_magnitude(servo) > 200 or
                    abs(servo['current']) > 20 or view['tilt_deg'] > 30):
                raise ValueError('搬运中夹持状态或倾角异常')
            transport = self.box['transport_height_mm']
            to_box = self.box['target_xy_mm'] - view['pad_midpoint_xy_mm']
            distance = np.linalg.norm(to_box)
            if self.phase == 'raise_block':
                if self.count >= 32 or np.linalg.norm(self.grip['fixed']-fixed) > 12:
                    raise ValueError('夹持抬高时漂移过大或未收敛')
                if height < transport-2:
                    return vertical(-min(4., transport-height), self.grip['fixed'])
                self.enter('carry')
            if self.phase == 'carry':
                if self.count >= 115 or height < transport-14 or height > transport+14:
                    raise ValueError('搬运高度偏离预期或尚未到达盒口')
                if distance > 6 or abs(height-transport) > 5:
                    xy = limited(to_box*.8, 4. if height >= transport-6 else 0.)
                    dz = np.clip((height-transport)*.65, -3.5, 3.5)
                    # Maintain reach at the far corner of the workspace.
                    pitch = int(np.clip(round((view['tilt_deg']-22)*4), -7, 0))
                    return arm(np.r_[xy, dz], pitch)
                if view.get('rim_match', 0.) < .30:
                    raise ValueError('未确认夹爪位于盒口上方')
                self.enter('place')
            if self.phase == 'place':
                if (self.count >= 32 or distance > 13 or view.get('rim_match', 0.) < .23 or
                        height < self.box['floor_mm']+19):
                    raise ValueError('放置时偏离盒口或高度异常')
                remaining = height-self.box['release_height_mm']
                if remaining > 2.5:
                    return vertical(min(3.5, remaining), fixed+to_box)
                self.release_area = view['held_area_px']
                self.enter('open')
        if self.phase == 'lower':
            if self.count >= 10:
                raise ValueError('放回时未收敛')
            remaining = height-self.grip['height']
            if remaining > 2.5:
                return vertical(min(3., remaining-1.), self.grip['fixed'])
            self.enter('open')
        if self.phase == 'open':
            if goals[0] < self.open_goal:
                return finger(min(self.open_goal, goals[0]+16))
            if view['gap_mm'] < 32:
                raise ValueError('夹爪未能张开')
            self.retreat_anchor = fixed
            self.enter('retreat')
        if self.phase == 'retreat':
            if self.count >= 28:
                raise ValueError('抬离时未收敛')
            if height < (self.box['retreat_height_mm'] if self.transferring else self.target[2]+35):
                return vertical(-3.5, self.retreat_anchor)
            self.enter('recheck')
        if self.phase == 'recheck':
            self.return_probes.append(view['red_height_mm'])
            if self.transferring:
                h = view['red_height_mm']
                in_tray = h is not None and abs(h-self.box['floor_mm']-self.target[2]) <= 8
                # At the tray the D455 may have no depth. A released cube
                # shrinks in the wrist image as the open fingers rise away.
                separated = h is None and view['held_area_px'] < .70*self.release_area
                self.inside.append(view['rim_match'] >= .23 and 700 < view['inside_area_px'] < 4200 and
                                   (in_tray or separated))
            if len(self.return_probes) < 3:
                return None
            if self.transferring:
                self.placed = sum(self.inside) >= 2
                self.reason = '已确认红块在盒内' if self.placed else '已在盒口松爪，未能确认红块落点'
            else:
                self.returned = sum(h is not None and abs(h-self.target[2]) <= 4 for h in self.return_probes) >= 2
                if not self.returned:
                    self.reason += '，未能复核红块回到桌面'
            self.enter('done')
        return None
