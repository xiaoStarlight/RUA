"""Single-owner RUA serial worker for discrete visual servo steps."""

from __future__ import annotations

import subprocess
import time

from PySide6.QtCore import Signal, Slot

from .handeye_capture import FOLLOWER
from .hardware import SERVO_IDS, ServoWorker, _DRIVE, _Motion, _TELEMETRY
from .hover_control import ELBOW_BUDGET, ELBOW_STEP, MAX_TICKS, check_positions, tracking_ok


def max_change(a, b):
    return max(abs(x-y) for x, y in zip(a, b, strict=True))


class HoverDrive(ServoWorker):
    observation = Signal(object, object)
    failed = Signal(str)
    sent = Signal(object)

    def __init__(self, limits, frames, *, pick=False, place=False):
        super().__init__(limits)
        self.frames = frames
        self.pick = pick
        self.place = pick and place
        self.open_goal = None
        self.carrying = False
        self.preparing = True
        self.goals = None
        self.elbow_budget = ELBOW_BUDGET

    @Slot()
    def open(self):
        try:
            if FOLLOWER is None or not FOLLOWER.exists():
                raise RuntimeError('请用 RUA_FOLLOWER_PORT 指定有效的从臂串口，见 docs/HANDEYE.md')
            port = FOLLOWER.resolve(strict=True)
            if subprocess.run(['fuser', str(port)], capture_output=True).returncode != 1:
                raise RuntimeError('从臂串口正被占用或无法确认空闲')
            self.connect_port(str(FOLLOWER))
            if self.port_handler is None:
                raise RuntimeError('从臂串口打开失败')
            self.port_handler.ser.exclusive = True
        except Exception as exc:
            self._stop_polling()
            self._close_port()
            self.failed.emit(str(exc))

    def read_state(self):
        raw, telemetry = [], []
        for sid in SERVO_IDS:
            if self._emergency.is_set():
                raise RuntimeError('急停已锁定')
            data, status, error = self.servo_handler.readTxRx(sid, 40, 16 + _TELEMETRY.size)
            if status or error or len(data) != 16 + _TELEMETRY.size:
                raise RuntimeError(f'ID {sid} 回读失败，通信 {status}，舵机错误 {error}')
            torque, _, goal, _, _ = _DRIVE.unpack(bytes(data[:8]))
            pos, speed, load, volts, temp, moving, current = _TELEMETRY.unpack(bytes(data[16:]))
            if self.goals is None:
                if torque != 0:
                    raise RuntimeError(f'ID {sid} 力矩未关闭，请勿手动摆姿')
            elif torque != 1 or goal != self.goals[sid-1]:
                raise RuntimeError(f'ID {sid} 力矩或目标不符')
            signed = self.servo_handler.scs_tohost
            if not 0 <= pos <= 4095 or not 95 <= volts <= 135 or not 0 < temp < 60:
                raise RuntimeError(f'ID {sid} 位置、电压或温度异常')
            raw.append(pos)
            telemetry.append(dict(torque=torque, goal=goal, speed=signed(speed, 15), moving=moving,
                                  load=signed(load, 15), current=signed(current, 15),
                                  temperature_c=temp, voltage_v=volts/10))
        if self.goals is not None:
            check_positions(raw, self.servo_limits)
            if max_change(self.goals, raw) > 50:
                raise RuntimeError('关节偏离目标过大')
        return dict(raw=raw, goals=self.goals, telemetry=telemetry, time=time.time(),
                    stationary=all(not (s['speed'] or s['moving']) for s in telemetry))

    def _bus_step(self):
        # Each tick checks all six goal and torque registers. No general-purpose
        # retry queue: a mismatch terminates this run, including during a move.
        if self._emergency.is_set():
            return
        try:
            frames = self.frames.copy()
            self.observation.emit(frames, self.read_state())
            self.poll_timer.start(145)
        except Exception as exc:
            self._reset_busy()
            self.pause_commands(True)
            self.failed.emit(str(exc))

    @Slot(object)
    def dispatch(self, request):
        try:
            if self._commands_paused.is_set() or self._emergency.is_set():
                return
            state = self.read_state()
            check_positions(state['raw'], self.servo_limits)
            if (not state['stationary'] or request['previous'] != self.goals or
                    max_change(state['raw'], request['raw']) > 2 or
                    not 0 <= time.time() - request['captured_at'] <= .45):
                raise ValueError('姿态或画面已变化，取消本步')
            if self.goals is None:
                if request['targets'] is not None:
                    raise ValueError('未建立原位保持')
                targets = state['raw']
                self.open_goal = 1790 if self.pick and targets[0] < 1760 else targets[0]
            else:
                targets = request['targets']
                check_positions(targets, self.servo_limits)
                phase = request['phase']
                allowed = (('prepare', 'elbow', 'approach', 'down', 'close', 'trial', 'lower', 'open', 'retreat',
                            'prelift', 'prelower') if self.pick else ('elbow', 'lift', 'align'))
                if self.place:
                    allowed += ('raise_block', 'carry', 'place')
                if phase not in allowed:
                    raise ValueError('当前模式不允许该动作')
                if phase != 'prepare':
                    self.preparing = False
                if phase == 'raise_block':
                    self.carrying = True
                if (not tracking_ok(self.goals, state['raw'], carrying=self.carrying) or max_change(targets, state['raw']) > 48 or
                        targets[1] != self.goals[1] or
                        not 0 < max_change(self.goals, targets) <= MAX_TICKS):
                    raise ValueError('目标超出步长或改变了腕旋')
                if phase == 'prepare':
                    if (not self.preparing or targets[1:] != self.goals[1:] or targets[0] > self.open_goal or
                            not 0 < targets[0]-self.goals[0] <= 16):
                        raise ValueError('原位准备时只能小步张开夹爪')
                elif phase == 'elbow':
                    expected = self.goals.copy()
                    expected[3] -= ELBOW_STEP
                    servo = state['telemetry'][3]
                    if (self.elbow_budget < ELBOW_STEP or targets != expected or
                            (servo['load'] & 1023) > 175 or abs(servo['current']) > 18):
                        raise ValueError('肘部起抬目标或负载异常')
                    self.elbow_budget -= ELBOW_STEP
                else:
                    self.elbow_budget = 0
                    if phase in ('prelift', 'prelower'):
                        sign = -1 if phase == 'prelift' else 1
                        if (targets[:3] != self.goals[:3] or targets[5] != self.goals[5] or
                                any(not 0 <= sign*(targets[i]-self.goals[i]) <= 5 for i in (3, 4))):
                            raise ValueError('换向时只允许肘部和肩部小步调整')
                    elif self.pick and phase in ('open', 'close'):
                        change = targets[0] - self.goals[0]
                        servo = state['telemetry'][0]
                        if phase == 'close' and ((servo['load'] & 1023) > 170 or abs(servo['current']) > 20):
                            raise ValueError('夹爪负载偏高，取消闭爪')
                        if (targets[1:] != self.goals[1:] or not 1630 <= targets[0] <= self.open_goal or
                                not 0 < (change if phase == 'open' else -change) <= 16):
                            raise ValueError('夹爪动作超出范围')
                    else:
                        pitch = sum(targets[2:5]) - sum(self.goals[2:5])
                        pitch_limit = 18 if self.pick and phase == 'approach' else 0
                        pitch_ok = -7 <= pitch <= 0 if phase == 'carry' else abs(pitch) <= pitch_limit
                        if targets[0] != self.goals[0] or not pitch_ok:
                            raise ValueError('配合运动超出俯仰或开度限制')
            speed = 40 if self.pick and request.get('phase') in ('close', 'down', 'lower', 'prelift', 'prelower') else 65
            motion = _Motion('visual', '原位保持' if self.goals is None else '视觉微调',
                             dict(zip(SERVO_IDS, targets)), speed=speed, acceleration=8)
            self._write_drive(motion, SERVO_IDS)
            self.goals = targets
            self.sent.emit(dict(time=time.time(), state=state, goals=targets, speed=motion.speed,
                                acceleration=motion.acceleration))
        except Exception as exc:
            self._reset_busy()
            self.pause_commands(True)
            self.failed.emit(str(exc))

    @Slot()
    def close_passive(self):
        # Only reached before enabling, or after a verified six-ID release.
        self._stop_polling()
        self._close_port()
        self.thread().quit()
