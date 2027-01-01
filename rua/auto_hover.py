"""Operator-assisted setup and automatic RGB lateral hover on the RUA bench."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QPushButton
from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtGui import QShortcut
import cv2
import numpy as np

from .handeye import check_side, stable_window, write_json
from .handeye_capture import Capture
from .hover_control import (LIFT_CLEARANCE_MM, TOLERANCE_MM, check_progress, check_view, correction,
                            error_mm, feedback_ready, tracking_ok)
from .hover_drive import HoverDrive, max_change
from .limits import ServoLimitStore


class AutoHover(Capture):
    pick_enabled = False
    command = Signal(object)
    release = Signal()
    disconnect_bus = Signal()

    def __init__(self, args, detector, seed):
        super().__init__(args)
        self.detector = detector
        self.target = np.array(seed['target_xyh_mm'])
        self.start_raw = seed['views'][-1]['raw']
        if not 22 <= self.target[2] <= 29:
            raise ValueError('本次自动悬停只适用于约 25 mm 的红色正方体')
        reference = cv2.imread(str(Path(seed['source']) / 'view-01/side.png'))
        self.fixed = self.lib.detect_charuco(reference, self.board, multiscale=False)
        self.limits = ServoLimitStore().all()
        write_json(self.session / 'limits.json', self.limits)
        self.drive = HoverDrive(self.limits, self.frames, pick=self.pick_enabled, place=getattr(args, 'place', False))
        self.serial = QThread(self)
        self.drive.moveToThread(self.serial)
        self.serial.started.connect(self.drive.open)
        self.drive.observation.connect(self.observe)
        self.drive.failed.connect(self.halt)
        self.drive.sent.connect(self.on_sent)
        self.drive.emergency_finished.connect(self.released)
        self.command.connect(self.drive.dispatch)
        self.release.connect(self.drive.emergency_stop)
        self.disconnect_bus.connect(self.drive.close_passive)
        self.mode = 'preview'
        self.powered = False  # Also true while a write's outcome is uncertain.
        self.ready = None
        self.latest_pair = None
        self.waiting = False
        self.first = self.previous = self.plan = None
        self.confirming = False
        self.steps = 0
        self.no_progress = 0
        self.direct = self.lifting = False
        self.lifts = 0
        self.elbow_steps = 0
        self.raised = False
        self.report = dict(limits=self.limits, events=[])
        self.setWindowTitle('RUA  ·  红块自动悬停')
        self.setStyleSheet(self.styleSheet() + ' QPushButton:disabled{background:#21394b;color:#81909d}')
        self.title.setText('正在检查六轴力矩与两路图像…')
        self.instructions.setText('保持起始姿态，等待检查。确保夹爪上方和至红块的路径无遮挡。')
        self.next.setText('工作区清空后点击绿色按钮。自动悬停结束后会保持力矩。')
        self.begin.setText('托稳后原位保持  ·  空格')
        self.begin.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.hold_key = QShortcut(Qt.Key.Key_Space, self)
        self.hold_key.setAutoRepeat(False)
        self.hold_key.activated.connect(self.begin.click)
        self.run_button = QPushButton('手已离开工作区  ·  开始自动悬停')
        self.run_button.clicked.connect(self.run_loop)
        for action in (self.begin, self.run_button):
            action.setStyleSheet('QPushButton:enabled{background:#087f65;font-weight:bold}')
        self.stop_button = QPushButton('停止后续纠偏  ·  保留力矩')
        self.stop_button.clicked.connect(lambda: self.halt('已手动停止'))
        self.off_button = QPushButton('我已托稳前臂  ·  释放六轴力矩')
        self.off_button.clicked.connect(self.power_off)
        self.estop = QPushButton('急停  ·  立即全臂失能  ·  Esc  ·  机械臂可能下坠')
        self.estop.setStyleSheet('background:#b42434;font-weight:bold')
        self.estop.clicked.connect(self.power_off)
        self.stop_key = QShortcut(Qt.Key.Key_Escape, self)
        self.stop_key.setAutoRepeat(False)
        self.stop_key.activated.connect(self.power_off)
        self.finish_button.setText('关闭窗口')
        for button in (self.run_button, self.stop_button, self.off_button, self.estop):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.layout().insertWidget(self.layout().count()-1, button)
        self.buttons()

    def buttons(self):
        direct = self.mode == 'preview' and self.direct
        self.begin.setVisible(not direct and self.mode == 'preview')
        self.begin.setEnabled(self.mode == 'preview' and not direct and self.ready is not None)
        self.run_button.setText('工作区已清空  ·  原位使能并自动抬升、悬停' if direct and self.lifting else
                                '手已离开工作区  ·  开始自动悬停')
        self.run_button.setEnabled((direct or self.mode == 'hold') and self.ready is not None)
        self.stop_button.setEnabled(self.mode == 'auto')
        self.off_button.setEnabled(self.powered and self.mode in ('hold', 'stopped'))
        self.finish_button.setEnabled(not self.powered)
        self.estop.setEnabled(self.mode not in ('releasing', 'released'))

    def start(self):
        self.start_cameras()
        self.serial.start()
        self.last_observation = time.monotonic()
        self.timer.start(200)

    def tick(self):
        if self.mode in ('preview', 'hold', 'auto'):
            now = time.monotonic()
            if now - self.last_observation > 2:
                self.halt('连续两秒未收到新遥测')
            elif (self.waiting or self.mode == 'auto') and now > self.deadline:
                self.halt('未能及时确认停稳或获得有效图像')

    def record(self, event, **data):
        self.report['events'].append(dict(event=event, at=time.time(), **data))
        write_json(self.session / 'run.json', self.report)
        print(event, data.get('message', ''), flush=True)

    def begin_capture(self):
        if self.mode != 'preview' or self.ready is None:
            return
        try:
            pair, view, overlay = self.ready
            self.save_observation(pair, view, overlay)
            self.mode = 'hold'
            self.instructions.setText('继续托稳前臂，正在核对六轴原位保持。')
            self.send(pair, None)
        except Exception as exc:
            self.halt(str(exc))

    def run_loop(self):
        if self.ready is None or not (self.mode == 'hold' or (self.mode == 'preview' and self.direct)):
            return
        if self.mode == 'preview':
            try:
                pair, view, overlay = self.ready
                self.save_observation(pair, view, overlay)
                self.mode = 'auto'
                self.instructions.setText('正在原位使能，核对力矩和姿态后自动开始。双手远离工作区。')
                self.send(pair, None)
            except Exception as exc:
                self.halt(str(exc))
            return
        self.mode = 'auto'
        self.ready = None
        self.history.clear()
        self.deadline = time.monotonic() + 5
        self.instructions.setText('正在横向对齐，双手远离工作区。每步停稳后重新测量。')
        self.next.setText('停止纠偏会保留力矩。急停会立即失能，机械臂可能下坠。')
        self.buttons()

    def send(self, pair, plan):
        state, front, depth, _, _ = pair
        request = dict(raw=state['raw'], previous=state['goals'], captured_at=min(front, depth.captured_at),
                       phase=plan['phase'] if plan else 'hold',
                       targets=plan['targets'] if plan else None)
        self.record('request', request=request, plan=plan)
        self.ready = None
        self.waiting = self.powered = True
        self.deadline = time.monotonic() + 5
        self.buttons()
        self.command.emit(request)

    @Slot(object)
    def on_sent(self, data):
        self.waiting = False
        self.history.clear()
        self.deadline = time.monotonic() + 5
        try:
            self.record('sent', **data)
        except OSError as exc:
            self.halt(str(exc))

    @Slot(object, object)
    def observe(self, frames, state):
        if self.mode not in ('preview', 'hold', 'auto') or self.waiting:
            return
        self.last_observation = time.monotonic()
        self.ready = None
        try:
            if not 0 <= time.time() - state['time'] <= .35:
                raise RuntimeError('遥测已过期')
            pair = self.process_frames(frames, state)
            if pair is not None:
                self.latest_pair = pair
                self.evaluate(pair)
        except ValueError as exc:
            if self.mode == 'auto':
                self.halt(str(exc))
            else:
                self.hint.setText(str(exc))
        except Exception as exc:
            self.halt(str(exc))
        self.buttons()

    def evaluate(self, pair):
        state, stamp, depth, images, detections = pair
        raw, goals = state['raw'], state['goals']
        w, side = detections
        if self.mode == 'preview':
            self.direct = max_change(raw, self.start_raw) <= 3
            self.lifting = False
        stage = f'自动抬升  ·  {self.lifts} 步' if self.lifting else f'横向对齐  ·  {self.steps} 步'
        label = {'preview': '六轴失能', 'hold': '六轴已使能', 'auto': stage}[self.mode]
        self.title.setText(label)
        wrist_limit = self.limits[3]
        self.info.setText(f'腕部 {w.n_corners} 角点   ·   D455 {side.n_corners} 角点   ·   ID 1–6   {raw}'
                          f"   ·   ID 3 限位 {wrist_limit['min']}–{wrist_limit['max']}")
        self.display_frames(images, detections)
        if self.mode == 'hold':
            self.instructions.setText('已读回六轴力矩和目标。确认前臂能自行保持后慢慢松手，再移开双手。')
            self.next.setText('双手移开后等画面稳定，再点击开始。若需调整，先托稳并释放力矩。')
        try:
            if w.n_corners < 8:
                raise ValueError('腕部可见棋盘角点不足 8 个')
            check_side(self.fixed, side)
            view, overlay = self.detector.align(images[0], w, raw, self.target)
        except ValueError as exc:
            # No motion on a lost target. A fresh measurement can resume the
            # loop within this step's deadline, without replaying a command.
            self.history.clear()
            self.hint.setText(f'等待画面恢复 · {exc}')
            return
        view['motion_enabled'] = goals is not None
        self.display_frames([overlay], [SimpleNamespace(corners_px=[])])
        self.title.setText(f"{label}    腕部 {view['error_mm']:.1f} / 参照 {view['seed_error_mm']:.1f} mm"
                           f"    估计距块顶 {view['clearance_mm']:.0f} mm")
        if self.mode == 'preview':
            self.lifting = self.direct and view['clearance_mm'] < 50
        if self.mode == 'auto':
            self.instructions.setText('正在分步向上抬升，双手远离工作区。' if self.lifting else
                                      '正在横向对齐，双手远离工作区。')
        feedback = self.mode == 'auto' and not self.confirming
        ready = feedback_ready if feedback else stable_window
        if not ready(self.history, stamp, depth.captured_at):
            self.hint.setText('等待新的同步画面和关节回读…')
            return
        check_view(view, self.limits, initial=goals is None, lifting=self.lifting)
        if goals is not None and not tracking_ok(goals, raw):
            raise ValueError('关节停稳位置与保持目标相差过大')
        if self.mode != 'auto':
            self.ready = pair, view, overlay
            self.hint.setText('已停稳，可按空格原位保持。' if goals is None and not self.direct else
                              '已停稳，确认工作区无人后点击开始。')
            return
        self.save_observation(pair, view, overlay)
        if self.first is None:
            self.first = view
        elif self.plan is not None:
            check_progress(self.first, self.previous, view, self.plan)
            if self.plan['phase'] == 'elbow':
                self.raised = (self.first['raw'][3] - raw[3] >= 3 and
                               view['clearance_mm'] - self.first['clearance_mm'] >= .8)
                if self.raised:
                    self.record('elbow_raised', steps=self.elbow_steps, clearance_mm=view['clearance_mm'])
                    self.first = view
            else:
                gain = (view['clearance_mm'] - self.previous['clearance_mm'] if self.lifting else
                        error_mm(self.previous) - error_mm(view))
                self.no_progress = self.no_progress + 1 if gain < .3 else 0
                if self.no_progress >= 3 and (self.lifting or error_mm(view) > TOLERANCE_MM):
                    raise ValueError('连续三次未观察到有效位移')
        if self.lifting and view['clearance_mm'] >= LIFT_CLEARANCE_MM:
            self.lifting = False
            self.first = view
            self.record('lift_complete', clearance_mm=view['clearance_mm'], steps=self.lifts)
        if self.confirming:
            if error_mm(view) <= TOLERANCE_MM:
                self.halt(f'连续两次偏差均在 5 mm 内，抬升 {self.lifts+self.elbow_steps} 步，纠偏 {self.steps} 步', success=True)
                return
            self.confirming = False
        elbow = self.lifting and not self.raised
        index = self.elbow_steps if elbow else (self.lifts if self.lifting else self.steps)
        self.plan = correction(self.detector.est, view, goals, self.limits, index, lifting=self.lifting, elbow=elbow)
        self.previous = view
        if self.plan is None:
            self.confirming = True
            self.hint.setText('已对齐，正在独立复测…')
            self.deadline = time.monotonic() + 4
            return
        if elbow:
            self.elbow_steps += 1
            self.hint.setText('肘部正在承重，等待确认向上位移…')
        elif self.lifting:
            self.lifts += 1
            self.hint.setText(f'正在执行第 {self.lifts} 步垂直抬升')
        else:
            self.steps += 1
            self.hint.setText(f'正在执行第 {self.steps} 步横向微调')
        self.send(pair, self.plan)

    def save_observation(self, pair, view, overlay):
        self.save_frames(pair)
        folder = self.session / f'view-{len(self.saved):02d}'
        write_json(folder / 'hover.json', view)
        if not cv2.imwrite(str(folder / 'overlay.png'), overlay):
            raise OSError('悬停图保存失败')
        self.record('observation', name=folder.name, mode=self.mode, error_mm=view['error_mm'],
                    seed_error_mm=view['seed_error_mm'], clearance_mm=view['clearance_mm'])

    @Slot(str)
    def halt(self, message, success=False):
        if self.mode in ('releasing', 'released', 'stopped'):
            return
        self.drive.pause_commands(True)
        self.mode = 'stopped'
        self.hint.setText(('悬停完成  ·  ' if success else '已停止  ·  ') + message)
        self.instructions.setText('请保持设备连接，先托稳前臂，再点击释放六轴力矩。' if self.powered
                                  else '未发送运动命令，可关闭窗口。')
        self.next.setText('已停止后续动作。')
        self.buttons()
        try:
            self.record('stop', success=success, message=message)
            if not success and self.latest_pair is not None:
                state, stamp, depth, images, detections = self.latest_pair
                write_json(self.session / 'last-observation.json', dict(state=state, wrist_time=stamp,
                           side=depth.metadata(), corners=[det.n_corners for det in detections]))
                for name, image in zip(('front', 'side'), images):
                    cv2.imwrite(str(self.session / f'last-{name}.png'), image)
        except OSError as exc:
            self.next.setText(str(exc))

    def power_off(self):
        if self.mode in ('releasing', 'released'):
            return
        self.mode = 'releasing'
        self.powered = True
        self.drive.latch_emergency()
        self.release.emit()
        self.title.setText('已锁定动作，正在核对力矩关闭…')
        self.buttons()

    @Slot(str, bool)
    def released(self, message, failed):
        self.powered = failed
        self.mode = 'stopped' if failed else 'released'
        self.title.setText('力矩状态未确认' if failed else '六轴力矩已关闭')
        self.instructions.setText(message)
        self.next.setText('请继续托稳，检查设备连接后再试失能。' if failed else '请托稳抬起，避开红块放回支撑处，再关闭窗口。')
        self.buttons()
        try:
            self.record('release', message=message, verified=not failed)
        except OSError as exc:
            self.hint.setText(str(exc))

    def closeEvent(self, event):
        if self.powered:
            self.halt('请托稳并确认失能后再关闭')
            event.ignore()
            return
        super().closeEvent(event)

    def finish(self, message):
        self.timer.stop()
        if self.serial.isRunning():
            self.disconnect_bus.emit()
            self.serial.wait()
        super().finish(message)
