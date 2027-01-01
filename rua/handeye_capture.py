"""Passive, guided RUA hand-eye acquisition. The only bus instruction is READ."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

# Import QtWidgets before QtGui and OpenCV on the desktop's PySide6 build.
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QShortcut
import cv2
import numpy as np

from .handeye import (BOARD, JOINT_IDS, REFERENCE, SESSIONS,
                      check_side, distinct, load_solver, read_json, solve, stable_window, write_json)
from .hardware import CameraWorker, SERVO_BAUD, SERVO_IDS, _TELEMETRY
from .jaw_height import FINGERS, HEIGHT_DIR, HeightEstimator


def follower_port():
    """Bind the follower explicitly, including on benches with a leader connected."""
    port = os.environ.get('RUA_FOLLOWER_PORT', '').strip()
    if not port:
        config = Path(os.environ.get('XDG_CONFIG_HOME', Path.home()/'.config'))
        file = config/'so_arm_viewer'/'follower-port'
        if file.is_file():
            port = file.read_text(encoding='utf-8').strip()
    return Path(port) if port else None


FOLLOWER = follower_port()
# Passive placement hints for this camera mount. No motion commands are generated.
STEPS = (
    (0, '棋盘居中，长边大致水平。让前臂有支撑，避免对相机施力。'),
    (0, '向左侧看板，略微抬高肘部。'),
    (0, '弯曲肘部 ID 4，改变手臂伸展距离，同时让棋盘保持可见。'),
    (0, '回到中间，改变腕部俯仰 ID 3，让棋盘在画面中上下移动。'),
    (-18, '向一侧转腕，让 ID 2 读数减小，保持棋盘居中。'),
    (-35, '继续同向转腕，向左偏一点。'),
    (-35, '保持腕旋，向右偏一点，同时换高度。'),
    (-18, '向中间回转，换俯仰角，让棋盘偏上。'),
    (18, '越过起始姿态向另一边转，ID 2 读数增大。'),
    (35, '继续同向转腕，向右偏一点。'),
    (35, '保持腕旋，向左偏一点，同时换高度。'),
    (18, '向中间回转，略微换俯仰角，让棋盘居中。'),
    (0, '验证 1/3 · 回到中间，选一个新的常用悬停姿态。'),
    (-15, '验证 2/3 · 轻微转腕，换肩肘角度，保持板面可见。'),
    (15, '验证 3/3 · 另一侧轻微转腕，换个高度。'),
)


def guide(index, current, origin):
    target, text = STEPS[index]
    angle = (current - origin) * 360 / 4096
    low, high = [round(origin + (target + d) * 4096 / 360) for d in (-7, 7)]
    return (low <= current <= high,
            f'第 {index+1} 组  ·  目标 {target:+d}°  /  当前 {angle:+.1f}°    ID 2 目标 {low}–{high}  /  当前 {current}',
            text)


def tilt_hint(saved, raw):
    """Require tilt diversity in addition to pan/roll, which may be nearly parallel."""
    if not saved:
        return ''
    poses = np.array([*saved, raw])
    if len(saved) >= 2 and np.ptp(poses[:, 3]) < 100:
        return '请改变肘部 ID 4 弯曲角度，读数跨度至少 100 计数（约 9°）。'
    if len(saved) >= 3 and np.ptp(poses[:, 2]) < 100:
        return '请改变腕部俯仰 ID 3，读数跨度至少 100 计数（约 9°）。'
    if len(saved) >= 4 and np.ptp(poses[:, 2:5].sum(axis=1)) < 150:
        return '夹爪朝向变化不足，请保持肩肘稳定，改变腕俯仰，让棋盘呈现不同倾角。'
    return ''


def sample(bus):
    raw, stationary = [], True
    for sid in SERVO_IDS:
        # Torque_Enable (40) through Present_Current (69-70) in one transaction.
        data, result, error = bus.readTxRx(sid, 40, 16 + _TELEMETRY.size)
        if result or error or len(data) != 16 + _TELEMETRY.size:
            raise RuntimeError(f'ID {sid} 回读失败，通信 {result}，错误 {error}')
        if data[0] != 0:
            raise RuntimeError(f'ID {sid} 力矩未关闭，请勿手动摆姿')
        pos, speed, _, _, _, moving, _ = _TELEMETRY.unpack(bytes(data[16:]))
        if not 0 <= pos <= 4095:
            raise RuntimeError(f'ID {sid} 位置超出单圈范围')
        raw.append(pos)
        stationary &= speed == 0 and moving == 0
    return {'time': time.time(), 'raw': raw, 'stationary': stationary}


class Capture(QWidget):
    def __init__(self, args):
        super().__init__()
        self.lib = load_solver(args.reference)
        self.board = self.lib.CharucoBoardSpec(**BOARD)
        self.session = args.session
        self.frames = {}
        self.threads = []
        self.history = deque(maxlen=7)
        self.saved = []
        self.fixed = None
        if args.extend:
            for view in sorted(args.extend.glob('view-*')):
                record = read_json(view / 'sample.json')
                self.saved.append(record['history'][-1]['raw'])
                if self.fixed is None:
                    self.fixed = self.lib.detect_charuco(cv2.imread(str(view / 'side.png')), self.board)
                shutil.copytree(view, self.session / view.name)
        self.previous = len(self.saved)
        self.goal = self.previous + 9 if self.previous else len(STEPS)
        self.recording = False
        self.running = True
        self.setWindowTitle('RUA  ·  ChArUco 手眼标定  /  只读采集')
        self.setStyleSheet('QWidget{background:#102231;color:#ecf5fb;font-size:17px} '
                           'QPushButton{background:#245569;padding:10px;border-radius:5px}')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        self.title = QLabel('正在检查六轴力矩与相机…')
        self.title.setStyleSheet('color:#6be4d4;font-size:23px;font-weight:bold')
        layout.addWidget(self.title)
        self.instructions = QLabel('托稳机械臂，缓慢改变观察角度和高度，每次停留约 2 秒。保持标定板、底座和 D455 固定。')
        layout.addWidget(self.instructions)
        row = QHBoxLayout()
        self.views = [QLabel('腕部 RGB')]
        if not args.height:
            self.views.append(QLabel('固定 D455'))
        for view in self.views:
            view.setFixedSize(560, 420)
            view.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(view)
        layout.addLayout(row)
        self.info, self.hint, self.next = QLabel(), QLabel('等待两路图像…'), QLabel()
        self.hint.setStyleSheet('color:#ffe09a;font-size:19px')
        for label in (self.info, self.hint, self.next):
            layout.addWidget(label)
        self.begin = QPushButton('底座已夹紧，板与 D455 已固定  ·  开始采集')
        self.begin.setEnabled(False)
        self.begin.clicked.connect(self.begin_capture)
        layout.addWidget(self.begin)
        self.finish_button = QPushButton('结束采集并关闭窗口  ·  已保存样本会保留')
        self.finish_button.clicked.connect(self.close)
        layout.addWidget(self.finish_button)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.port = None
        self.started = time.monotonic()
        self.cams = [CameraWorker(args.front, 640, 480, 30, 'MJPG')]
        if not args.height:
            self.cams.append(CameraWorker(args.side, 640, 480, 30, 'YUYV'))

    def start(self):
        from scservo_sdk.port_handler import PortHandler
        from scservo_sdk.sms_sts import sms_sts

        if FOLLOWER is None or not FOLLOWER.exists():
            raise RuntimeError('请用 RUA_FOLLOWER_PORT 指定有效的从臂串口，见 docs/HANDEYE.md')
        if subprocess.run(['fuser', str(FOLLOWER.resolve())], capture_output=True).returncode == 0:
            raise RuntimeError('从臂串口正被占用，请先关闭其他控制端')
        self.port = PortHandler(str(FOLLOWER))
        if not self.port.setBaudRate(SERVO_BAUD):
            raise RuntimeError('从臂串口打开失败')
        self.port.ser.exclusive = True
        self.bus = sms_sts(self.port)
        sample(self.bus)
        self.progress()
        self.start_cameras()
        self.timer.start(150)

    def start_cameras(self):
        for index, worker in enumerate(self.cams):
            def receive(image, jpeg, depth, heat, i=index):
                timestamp = depth.captured_at if depth is not None else time.time()
                self.frames[i] = (timestamp, image, depth)
                self.cams[i].frame_pending.clear()
            worker.frame_ready.connect(receive, Qt.ConnectionType.DirectConnection)
            thread = threading.Thread(target=worker.run)
            thread.start()
            self.threads.append(thread)

    def progress(self):
        state = '已采集' if self.recording else '预览中，未开始'
        self.title.setText(f'RUA  ·  六轴力矩关闭  ·  {state} {len(self.saved)} / {self.goal} 组')

    def begin_capture(self):
        self.history.clear()
        self.recording = True
        self.started = time.monotonic()
        self.begin.hide()
        self.progress()

    def finish(self, message):
        self.timer.stop()
        self.begin.hide()
        self.running = False
        for worker in self.cams:
            worker.stop()
        if self.port:
            self.port.closePort()
            self.port = None
        for thread in self.threads:
            thread.join(timeout=4)
        self.threads.clear()
        self.title.setText(f'已结束  ·  已保存 {len(self.saved)} 组')
        self.hint.setText(message)
        self.next.setText(str(self.session))
        print(message, self.session, flush=True)

    def closeEvent(self, event):
        if self.running:
            self.finish('已手动结束')
        event.accept()

    def tick(self):
        try:
            self.update_sample()
        except Exception as exc:
            self.finish(f'采集停止 · {exc}')

    def read_frames(self):
        if time.monotonic() - self.started > 1800:
            self.finish('已到 30 分钟，采集已停止')
            return
        frames = self.frames.copy()
        now = sample(self.bus)
        return self.process_frames(frames, now)

    def process_frames(self, frames, now):
        self.history.append(now)
        if len(frames) < len(self.cams) or (len(self.cams) == 2 and frames[1][2] is None):
            if time.monotonic() - self.started > 10:
                raise RuntimeError('相机未就绪，请检查连接与设备占用')
            return
        if now['time'] - min(frame[0] for frame in frames.values()) > 1:
            raise RuntimeError('图像超时')
        images, detections = [], []
        for index in range(len(self.cams)):
            image = frames[index][1]
            if (image.width(), image.height()) != (640, 480):
                raise RuntimeError('本次标定要求图像为 640×480')
            bgr = np.ndarray((480, 640, 3), np.uint8, buffer=image.constBits(),
                             strides=(image.bytesPerLine(), 3, 1)).copy()
            images.append(bgr)
            det = self.lib.detect_charuco(bgr, self.board, multiscale=False)
            detections.append(det)
        return now, frames[0][0], frames[1][2] if 1 in frames else None, images, detections

    def display_frames(self, images, detections, measurement=None):
        for view, bgr, det in zip(self.views, images, detections):
            overlay = bgr.copy()
            for pt in det.corners_px:
                cv2.circle(overlay, tuple(np.rint(pt).astype(int)), 3, (55, 245, 98), -1)
            if measurement:
                result, outlines = measurement
                for name, line, color in zip(FINGERS, outlines, ((255, 205, 20), (0, 140, 255))):
                    uv = result[name]['front_px']
                    cv2.polylines(overlay, [line], True, color, 1, cv2.LINE_AA)
                    cv2.drawMarker(overlay, tuple(np.rint(uv).astype(int)), color, cv2.MARKER_CROSS, 12, 2)
            preview = QImage(overlay.data, 640, 480, overlay.strides[0], QImage.Format.Format_BGR888)
            view.setPixmap(QPixmap.fromImage(preview).scaledToWidth(view.width(), Qt.TransformationMode.SmoothTransformation))

    def update_sample(self):
        pair = self.read_frames()
        if pair is None:
            return
        now, front_time, depth, images, detections = pair
        self.display_frames(images, detections)
        wrist, fixed = detections
        raw = now['raw']
        self.info.setText(f'腕部 {wrist.n_corners} 角点    ·    D455 {fixed.n_corners} 角点    ·    ID 1–6    {raw}')
        if not self.previous:
            ready, target, instruction = guide(len(self.saved), raw[1], self.saved[0][1] if self.saved else 970)
            self.title.setText(f'六轴失能   {len(self.saved)}/{self.goal}    {target}')
            self.next.setText(instruction)
        if not self.recording:
            self.begin.setEnabled(min(wrist.n_corners, fixed.n_corners) >= 8 and (bool(self.previous) or ready))
            self.hint.setText('预览中 · 调整腕旋到目标范围，两路各至少 8 个绿点，固定好后点击开始。')
            return
        roll = raw[1] - self.saved[0][1] if self.saved else 0
        if self.previous:
            self.next.setText(f'补采腕旋  ·  ID 2 相对首组 {roll * 360 / 4096:+.1f}°    请绕夹爪轴线交替向两边旋转，同时改变高度和俯仰。')
        elif not ready:
            self.hint.setText('请轻转夹爪所在的腕部，让 ID 2 数值进入上方目标范围。不要拉扯线缆。')
            return
        if wrist.n_corners < 8 or fixed.n_corners < 8:
            self.hint.setText('两路画面各需至少 8 个绿点，请调整腕部视野或移开遮挡。')
            return
        if self.fixed is not None:
            try:
                check_side(self.fixed, fixed)
            except ValueError as exc:
                self.hint.setText(str(exc))
                return
        hint = tilt_hint(self.saved, raw)
        if hint:
            self.hint.setText(hint)
            return
        roll_start, per_side = self.previous, 3
        need_roll = self.previous and len(self.saved) < roll_start + per_side * 2
        if need_roll and abs(roll) < 120:
            self.hint.setText('请转动腕部，让画面中的棋盘转过至少约 11°，勿拉紧相机线。')
            return
        if need_roll:
            count = sum((p[1] - self.saved[0][1]) * roll > 0 for p in self.saved[roll_start:])
            if count >= per_side:
                self.hint.setText(f'这一侧已采 {per_side} 组，请从起始角度向另一侧转动腕部。')
                return
        if not distinct(raw, self.saved):
            self.hint.setText('这个姿态已记录，请托稳并换一个角度。只开合夹爪不计数。')
            return
        if not stable_window(self.history, front_time, depth.captured_at):
            self.hint.setText('请托稳并静止约 2 秒，符合条件后自动保存。')
            return
        self.save_frames(pair)
        if self.fixed is None:
            self.fixed = fixed
        self.progress()
        self.hint.setText('已保存，可以调整下一个姿态。')
        if len(self.saved) == self.goal:
            self.finish('采集完成，请托稳机械臂放回支撑处，可关闭窗口。')

    def save_frames(self, pair, height=None):
        now, front_time, depth, images, detections = pair
        raw = now['raw']
        folder = self.session / f'view-{len(self.saved)+1:02d}'
        temp = folder.with_name('.' + folder.name)
        temp.mkdir()
        for file, img in zip(('front.png', 'side.png'), images):
            if not cv2.imwrite(str(temp / file), img):
                raise OSError(f'{file} 保存失败')
        if depth is not None:
            (temp / 'depth.png').write_bytes(depth.png)
        write_json(temp / 'sample.json', dict(history=list(self.history), wrist_time=front_time,
                                               side=depth.metadata() if depth is not None else None,
                                               corners=[d.n_corners for d in detections]))
        if height is not None:
            write_json(temp / 'height.json', height)
        temp.rename(folder)
        self.saved.append(raw)
        self.history.clear()
        print(folder.name, raw, flush=True)


class HeightCapture(Capture):
    def __init__(self, args, estimator):
        super().__init__(args)
        self.estimator = estimator
        self.setWindowTitle('RUA  ·  夹爪高度复核  /  腕部 RGB 只读')
        self.instructions.setText('保持开度，托住手臂，让较低指尖刚好轻触标定纸。碰到即停，勿按压或拖动。')
        self.hint.setText('正在检查腕部相机与舵机…')
        self.next.setText('蓝色为固定指，橙色为活动指。十字为预测最低点，请以实际轻触为准。')
        self.begin.setText('我已确认指尖刚好碰到纸面  ·  记录零点（空格）')
        self.begin.setStyleSheet('QPushButton:disabled{background:#243844;color:#93a9b4}')
        self.shortcut = QShortcut(Qt.Key.Key_Space, self)
        self.shortcut.setAutoRepeat(False)
        self.shortcut.activated.connect(self.begin.click)
        self.goal = 3
        self.released = True
        self.errors = []
        self.pending = False

    def progress(self):
        self.title.setText(f'六轴失能  ·  腕部 RGB  ·  轻触零点 {len(self.saved)} / {self.goal}')

    def begin_capture(self):
        # Consume the request on the next tick only, even if that frame fails.
        self.pending = True
        self.begin.setEnabled(False)

    def update_sample(self):
        save, self.pending = self.pending, False
        self.begin.setEnabled(False)
        pair = self.read_frames()
        if pair is None:
            return
        now, front_time, _, images, detections = pair
        raw = now['raw']
        self.info.setText(f'腕部 {detections[0].n_corners} 个角点    ·    ID 1–6   {raw}')
        if self.saved and np.max(np.abs(np.subtract(self.saved[-1][1:], raw[1:]))) >= 25:
            self.released = True
        try:
            if not stable_window(self.history, front_time):
                raise ValueError('请托稳约 2 秒，静止后再确认轻触。')
            result, lines = self.estimator.measure(self.lib, self.board, detections[0], raw)
        except ValueError as exc:
            self.display_frames(images, detections)
            self.progress()
            self.hint.setText(('未保存，请重试。' if save else '') + str(exc))
            return
        self.display_frames(images, detections, (result, lines))
        fixed, moving = [result[name]['visual_mm'] for name in FINGERS]
        self.title.setText(f'六轴失能    {len(self.saved)}/{self.goal}    离纸估计    固定指 {fixed:.1f} mm    活动指 {moving:.1f} mm')
        if not self.released:
            self.hint.setText('请先托起夹爪，再换到标定纸上的另一处轻触。')
            return
        self.hint.setText('只在实际轻触纸面时按一次空格。不要为了让数字归零而用力。')
        self.begin.setEnabled(True)
        if not save:
            return
        result['reference'] = dict(method='operator_confirmed_paper_contact', height_mm=0.)
        error = result['lowest_mm']
        self.save_frames(pair, height=result)
        self.errors.append(error)
        self.released = False
        self.begin.setEnabled(False)
        self.next.setText(f'已记录第 {len(self.saved)} 组    ·    视觉估计减零点 {error:+.1f} mm    ·    请先托起再换位置。')
        print(self.next.text(), flush=True)
        if len(self.saved) == self.goal:
            self.finish(f'请托稳放回支撑处。三次零点偏差为 {np.round(self.errors, 1).tolist()} mm，可关闭窗口。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--front', type=int, default=0)
    parser.add_argument('--side', type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extend', type=Path, help='保留原始会话，在同一架设下补采 9 组腕旋姿态')
    mode.add_argument('--height', action='store_true', help='只读复核夹指离板高度')
    parser.add_argument('--profile', type=Path, default=HEIGHT_DIR / 'jaw-profile.json', help='本机夹指轮廓拟合结果')
    args = parser.parse_args()
    if args.extend:
        if (args.extend / 'INVALIDATED.txt').exists():
            parser.error('原会话已作废，请从零开始采集')
        previous = read_json(args.extend / 'session.json')
        if (previous['mapping'] != JOINT_IDS or previous['board'] != BOARD
                or previous['port'] != str(FOLLOWER) or previous['front'] != args.front
                or previous['side'] != args.side or not (args.extend / 'view-01').is_dir()):
            parser.error('原会话与当前配置不同')
    os.umask(0o077)
    if args.height:
        try:
            estimator = HeightEstimator(args.reference, read_json(args.profile))
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f'无法载入夹指模型与标定 · {exc}')
    folder = HEIGHT_DIR if args.height else SESSIONS
    folder.mkdir(parents=True, exist_ok=True)
    args.session = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=folder))
    if args.height:
        write_json(args.session / 'jaw-profile.json', estimator.profile)
    write_json(args.session / 'session.json', dict(board=BOARD, mapping=JOINT_IDS, port=str(FOLLOWER),
                                                  front=args.front, side=None if args.height else args.side,
                                                  extended_from=str(args.extend) if args.extend else None))
    print(args.session, flush=True)
    app = QApplication([])
    window = HeightCapture(args, estimator) if args.height else Capture(args)
    window.show()
    try:
        window.start()
        status = app.exec()
    finally:
        if window.running:
            window.finish('退出采集')
    if not args.height and len(window.saved) == window.goal:
        try:
            result = solve(args.session, args.reference)
        except ValueError as exc:
            print(f'标定未通过 · {exc}。原始样本保留在 {args.session}')
            return 2
        write_json(args.session / 'diagnostic.json', result)
        print('标定诊断已保存', args.session / 'diagnostic.json')
    return status


if __name__ == '__main__':
    raise SystemExit(main())
