"""One-click red cube trial using the live RUA camera and servo workers."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from .auto_hover import AutoHover
from .box import RIM_PX, BoxTracker, box_geometry, check_transfer_view, rim_match
from .handeye import check_side, side_rays, stable_window, write_json
from .hover_control import feedback_ready
from .hover_drive import max_change
from .pick_control import PickController, load_magnitude


LABELS = dict(start='原位保持', prepare='原位张爪', elbow='肘部起抬', approach='抬高、调直并对齐', down='视觉下探',
              close='小步闭爪', trial='短距离试抬', verify='复核红块高度', lower='放回原位',
              raise_block='持块抬高', carry='搬运至盒口', place='放入纸盒',
              open='松开夹爪', retreat='抬离红块', recheck='复核红块落点', done='操作结束')


def red_mask(image):
    b, g, r = cv2.split(image.astype(np.int16))
    return ((r > 70) & (r-g > 34) & (r-b > 24)).astype(np.uint8)


def red_height(image, depth, side_board, seed, ceiling=65.):
    """Robust top height from registered depth on the red interior near the seed."""
    mask = cv2.erode(red_mask(image), np.ones((5, 5), np.uint8))
    valid = (depth.raw > 0) & (depth.raw < 65535)
    y, x = np.where(mask & valid)
    if len(x) < 24 or len(x) > 5000:
        return None
    rays = side_rays(SimpleNamespace(corners_px=np.c_[x,y]), depth.metadata())
    xyz = (rays * depth.raw[y,x,None]*depth.scale_mm - side_board[:3,3]*1000) @ side_board[:3,:3]
    h = -xyz[np.linalg.norm(xyz[:,:2]-seed[:2], axis=1) < 22, 2]
    h = h[(h > 0) & (h < ceiling)]
    if len(h) < 24:
        return None
    top = np.percentile(h, 75)
    surface = h[np.abs(h-top) < 2.5]
    return float(np.median(surface)) if len(surface) >= 20 else None


def near_view(detector, image, wrist, raw, seed, phase):
    """At contact the fingers obscure the contour. Track the red patch and board separately."""
    pose = detector.wrist_board(wrist)
    est = detector.est
    target = seed * [.001, .001, -.001]
    # Keep the initial support plane as the vertical reference even during lift.
    uv = cv2.projectPoints(target, pose[:3,:3], pose[:3,3], est.k, est.d)[0].reshape(2)
    red = red_mask(image)
    candidates = [c for c in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                  if cv2.contourArea(c) > 350 and cv2.pointPolygonTest(c, tuple(uv), True) > -22]
    if len(candidates) != 1:
        raise ValueError('腕部未能确认夹指间的红块')
    contour = candidates[0]
    # Inside the projected top, require real red pixels, not a surrounding blob.
    x, y = np.rint(uv).astype(int)
    patch = red[max(0,y-22):y+23, max(0,x-22):x+23]
    fraction = float(patch.mean()) if patch.size else 0.
    if fraction < (.62 if phase == 'down' else .18):
        raise ValueError('红块偏离预计位置或被遮挡')
    view, overlay = detector.jaw_view(image, pose, raw, seed, target, contour)
    view.update(target_source='board_and_red_patch', red_fraction=fraction)
    return view, overlay


class PickWindow(AutoHover):
    pick_enabled = True

    def __init__(self, args, detector, seed):
        self.placing = args.place
        box = box_geometry(seed) if self.placing else None
        super().__init__(args, detector, seed)
        self.control = PickController(detector.est, self.target, self.limits, box)
        if box:
            self.tracker = BoxTracker(detector, box)
            write_json(self.session/'box.json', box)
        self.side_board = np.array(seed['views'][-1]['T_side_board'])
        self.setWindowTitle('RUA  ·  红块视觉试抓')
        self.instructions.setText('保持机械臂有支撑，清空工作区。程序将抬高、下探、闭爪、试抬并放回红块。')
        if self.placing:
            self.setWindowTitle('RUA  ·  红块抓取入盒')
            self.instructions.setText('保持机械臂有支撑，清空机械臂至纸盒的整个工作区。确认试抬后将自动搬运入盒。')
        self.next.setText('试抓时双手远离工作区。红色按钮或 Esc 会立即失能。')
        self.stop_button.setText('停止后续动作  ·  保留力矩')
        self.last_issue = ''

    def buttons(self):
        super().buttons()
        self.begin.hide()
        self.begin.setEnabled(False)
        self.run_button.setText('工作区已清空  ·  自动抓取并放入纸盒' if self.placing else
                                '工作区已清空  ·  自动对齐、试抓并放回')

    def evaluate(self, pair):
        state, stamp, depth, images, detections = pair
        raw = state['raw']
        phase = self.control.phase
        self.direct = max_change(raw, self.start_raw) <= 3
        self.display_frames(images, detections)
        wrist, side = detections
        label = '六轴失能' if self.mode == 'preview' else LABELS[phase]
        self.title.setText(label)
        self.info.setText(f"腕部 {wrist.n_corners} 角点   ·   固定 {side.n_corners} 角点   ·   ID 1–6   {raw}"
                          f"   ·   夹爪负载 {load_magnitude(state['telemetry'][0])}")
        try:
            if not self.control.transferring:
                check_side(self.fixed, side)
            if self.control.transferring:
                view, overlay = self.tracker.observe(images[0], wrist, raw, red_mask(images[0]), phase)
            elif phase in ('start', 'prepare', 'elbow', 'approach'):
                view, overlay = self.detector.align(images[0], wrist, raw, self.target)
                view['target_source'] = 'wrist_contour'
            else:
                view, overlay = near_view(self.detector, images[0], wrist, raw, self.target, phase)
            if self.placing:
                view['fixed_rim_match'] = rim_match(images[1], RIM_PX)
                if self.control.transferring:
                    check_transfer_view(self.fixed, side, view)
                elif view['fixed_rim_match'] < .32:
                    raise ValueError('固定相机未能确认纸盒边沿')
        except ValueError as exc:
            self.history.clear()
            self.last_issue = str(exc)
            self.hint.setText(f'暂停发动作，等待新画面 · {exc}')
            return
        self.last_issue = ''
        if self.control.transferring:
            location = (self.control.box['target_xy_mm'] if phase in ('open', 'retreat', 'recheck')
                        else view['pad_midpoint_xy_mm'])
            measured = red_height(images[1], depth, self.side_board, location, 145.)
        else:
            measured = red_height(images[1], depth, self.side_board, self.target)
        view.update(phase=phase, motion_enabled=state['goals'] is not None, red_height_mm=measured)
        self.display_frames([overlay], [SimpleNamespace(corners_px=[])])
        block = '遮挡' if measured is None else f'{measured:.1f} mm'
        self.title.setText(f"{label}   ·   指尖离纸约 {min(view['visual_heights_mm']):.1f} mm   ·   "
                           f"红块顶面 {block}   ·   指间距约 {view['gap_mm']:.1f} mm")
        self.hint.setText(f"夹爪倾角 {view['tilt_deg']:.1f}°    ·    已发送 {self.control.total} 步")
        if self.mode == 'preview':
            if not self.direct:
                raise ValueError('起始位置已变化，请在支撑处重新采集')
            self.control.check(view, state)
            if measured is None or abs(measured-self.target[2]) > 4:
                raise ValueError('等待固定相机核对红块顶面高度')
            if stable_window(self.history, stamp, depth.captured_at):
                self.ready = pair, view, overlay
                self.hint.setText('已停稳，双手移开后点击绿色按钮。')
            return
        self.instructions.setText('双手远离工作区。试抬确认后将自动抬高、搬运并放入纸盒。' if self.placing else
                                  '根据实时画面和关节回读控制。双手远离工作区，试抬后自动放回。')
        if not feedback_ready(self.history, stamp, depth.captured_at):
            return
        if self.placing and (phase == 'verify' or view.get('pose_source') == 'charuco'):
            self.tracker.anchor(view)
        plan = self.control.plan(view, state)
        self.save_observation(pair, view, overlay)
        if self.control.phase == 'done':
            self.record('trial', confirmed=self.control.confirmed, returned=self.control.returned, placed=self.control.placed,
                        grip=self.control.grip, red_heights_mm=self.control.probes,
                        return_heights_mm=self.control.return_probes, message=self.control.reason)
            success = self.control.placed if self.placing else self.control.confirmed and self.control.returned
            self.halt(self.control.reason + '，已张爪并抬离。', success=success)
            if success:
                self.hint.setText('入盒完成 · 已复核盒内红块，夹爪已抬离。' if self.placing else
                                  '试抓完成 · 红块已抬起并放回，夹爪已抬离。')
        elif plan is not None:
            self.send(pair, plan)

    def halt(self, message, success=False):
        if message == '未能及时确认停稳或获得有效图像' and self.last_issue:
            message = self.last_issue
        super().halt(message, success)
