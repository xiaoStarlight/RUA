"""Offscreen regression tests. No serial device or camera is opened."""

import json
import os
import struct
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from scservo_sdk.scservo_def import INST_READ, INST_SYNC_WRITE, INST_WRITE

from rua.api import DashboardState
from rua.hardware import SERVO_IDS
from rua.limits import ServoLimitStore
from rua.viewer import MainWindow


class SimulatedBus:
    """Transport under the real Seeed packet handler. Goals and positions are independent."""

    def __init__(self, port):
        self.port = port
        self.reply = bytearray()
        self.positions = {}
        self.goals = {}
        self.frames = []
        self.traffic = []
        self.stuck_enabled = set()
        self.miss_once = set()
        self.offline = set()
        self.faults = {}
        self.release_errors = {}
        self.events = Mock()
        self.events.attach_mock(port.closePort, 'close')
        port.writePort.side_effect = self.write
        port.readPort.side_effect = self.read
        port.isPacketTimeout.return_value = True

    def read(self, length):
        data = self.reply[:length]
        del self.reply[:length]
        return data

    def write(self, packet):
        assert packet[:2] == [255, 255] and (sum(packet[2:]) & 255) == 255
        assert packet[3] + 4 == len(packet)
        self.traffic.append(('tx', bytes(packet)))
        sid, op, address = packet[2], packet[4], packet[5]
        payload = bytes(packet[6:-1])
        data = b''
        error = 0
        if op == INST_SYNC_WRITE:
            if payload[0] == 1:
                assert (sid, address) == (254, 40)
                assert list(struct.iter_unpack('BB', payload[1:])) == [(i, 0) for i in SERVO_IDS]
                for i in SERVO_IDS:
                    if i not in self.stuck_enabled:
                        self.goals[i] = (0, *self.goals.get(i, (0, 0, 0))[1:])
                self.events.release_all()
                return len(packet)
            assert (sid, address, payload[0]) == (254, 40, 8)
            frame = {}
            for joint, torque, acc, goal, duration, speed in struct.iter_unpack('<BBBHHH', payload[1:]):
                assert torque == 1 and duration == 0 and joint not in frame
                frame[joint] = (goal, speed, acc)
                if joint not in self.miss_once:
                    self.goals[joint] = (torque, acc, goal)
                self.miss_once.discard(joint)
            self.frames.append(frame)
            return len(packet)
        if op == INST_READ:
            if sid in self.offline:
                return len(packet)
            error = self.faults.get(sid, 0)
            if address == 40:
                data = struct.pack('<BBH', *self.goals.get(sid, (0, 0, 0)))
                if payload[0] == 31 and sid in self.positions:
                    data += bytes(12) + struct.pack('<HHHBBxxBxxH', self.positions[sid], 0, 0, 120, 30, 0, 0)
            elif address == 56:
                if sid not in self.positions:
                    return len(packet)
                data = struct.pack('<H', self.positions[sid]) + bytes(13)
            else:
                raise AssertionError(address)
            data = data[:payload[0]]
        elif op == INST_WRITE:
            assert address == 40 and payload == b'\x00'
            self.events.torque(sid, address, payload[0])
            error = self.release_errors.get(sid, 0)
            if error is None:
                return len(packet)
            if isinstance(error, Exception):
                raise error
            if not error and sid not in self.stuck_enabled:
                self.goals[sid] = (0, *self.goals.get(sid, (0, 0, 0))[1:])
        else:
            raise AssertionError(op)
        body = bytes([sid, len(data) + 2, error]) + data
        self.reply = bytearray(b'\xff\xff' + body + bytes([~sum(body) & 255]))
        self.traffic.append(('rx', bytes(self.reply)))
        return len(packet)


class ServoViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def wait_for(self, condition):
        deadline = time.monotonic() + 4
        while not condition():
            if time.monotonic() >= deadline:
                self.fail(f"Timed out: {self.window.connection_label.text()}")
            self.app.processEvents()
            time.sleep(0.005)  # Give the Python serial and HTTP workers a turn.

    def setUp(self):
        config = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, XDG_CONFIG_HOME=config))
        limits = ServoLimitStore()
        for sid in SERVO_IDS:
            limits.set(sid, 1600, 2000)
        self.port = self.enterContext(patch('scservo_sdk.port_handler.PortHandler')).return_value
        self.port.is_using = False
        self.sim = SimulatedBus(self.port)
        self.bus = self.sim.events
        self.confirm = self.enterContext(patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes))
        self.warning = self.enterContext(patch.object(QMessageBox, 'warning'))
        self.window = MainWindow()
        self.addCleanup(self.close_window)
        self.window.show()
        self.window.port_combo.addItem('Test', 'fake-port')
        self.window.port_combo.setCurrentIndex(1)

    def close_window(self):
        self.confirm.return_value = QMessageBox.StandardButton.Yes
        if self.window.isVisible():
            self.window.close()
        self.wait_for(lambda: not self.window.isVisible() and not self.window.servo_thread.isRunning())

    def connect(self):
        self.window.connect_button.click()
        self.wait_for(lambda: set(self.window._last_snapshot) == set(SERVO_IDS))

    def assert_released_before_close(self):
        self.assertEqual(self.bus.mock_calls, [call.torque(i, 40, 0) for i in SERVO_IDS] + [call.close()])

    def post_ai(self, path, payload):
        server = self.window.api_server
        request = Request(f'http://127.0.0.1:{server.port}/api/v1/{path}',
                          data=json.dumps(payload).encode(),
                          headers={'Authorization': f'Bearer {server.token}', 'Content-Type': 'application/json'})
        def send():
            with urlopen(request, timeout=4) as response:
                return json.load(response)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(send)
            self.wait_for(future.done)
            self.assertTrue(future.result()['ok'])

    def test_ai_preview_identical_wire_traffic(self):
        self.sim.positions = dict.fromkeys(SERVO_IDS, 1700)
        self.connect()
        w = self.window
        w.api_server.start(0)
        goals = {i: 1860 + i for i in SERVO_IDS}
        payload = {'positions': goals, 'speed': 400, 'acceleration': 20}
        runs = []
        for animate in (False, True):
            if animate:
                w.servo_worker.ai_targets_sent.connect(w._preview_ai_targets)
            else:
                w.servo_worker.ai_targets_sent.disconnect(w._preview_ai_targets)
            previous_snapshot = w._last_snapshot
            self.sim.traffic.clear()
            started = time.monotonic()
            self.post_ai('pose/move', payload)
            if animate:
                self.wait_for(lambda: 1700 < w.position_slider.value() < goals[1])
                self.assertEqual(w.position_slider.value(), w.multi_sliders[1].value())
                self.assertEqual(w.position_spin.value(), goals[1])
                self.assertEqual([w.multi_spins[i].value() for i in SERVO_IDS], list(goals.values()))
                self.assertIn('估算', w.ai_indicator.text())
                self.wait_for(lambda: not w._preview_timer.isActive())
                self.assertEqual([w.multi_sliders[i].value() for i in SERVO_IDS], list(goals.values()))
                self.assertEqual(w.multi_current_labels[1].text(), '1700')
            else:
                self.assertFalse(w._preview_timer.isActive())
            # A fixed wait can stop in the middle of the six separate reads.
            # Compare a full post-command sample, including the following idle gap.
            self.wait_for(lambda: w._last_snapshot is not previous_snapshot and time.monotonic() - started >= 0.50)
            runs.append(self.sim.traffic.copy())
        # One sync command, six goal checks, one ordinary six-ID status sample.
        self.assertEqual([kind for kind, _ in runs[0]], ['tx'] + ['tx', 'rx'] * 12)
        self.assertEqual([(p[2], p[4], p[5], p[6]) for kind, p in runs[0] if kind == 'tx'],
                         [(254, INST_SYNC_WRITE, 40, 8)] +
                         [(i, INST_READ, 40, 4) for i in SERVO_IDS] +
                         [(i, INST_READ, 56, 15) for i in SERVO_IDS])
        self.assertEqual(runs[0], runs[1])

    def test_api_distinguishes_register_retry_from_position_error(self):
        self.sim.positions = dict.fromkeys(SERVO_IDS, 1700)
        self.connect()
        w = self.window
        w.api_server.start(0)
        self.sim.miss_once = {4}
        self.sim.positions.update({1: 1800, 2: 1800, 3: 1772, 4: 1830, 5: 1831, 6: 1800})
        self.post_ai('pose/move', {'positions': dict.fromkeys(SERVO_IDS, 1800)})
        self.wait_for(lambda: (w.api_state.status()['servos']['4']['drive'] or {}).get('settled'))
        req = Request(f'http://127.0.0.1:{w.api_server.port}/api/v1/status',
                      headers={'Authorization': f'Bearer {w.api_server.token}'})
        with urlopen(req, timeout=2) as response:
            state = json.load(response)
        drives = {int(sid): data['drive'] for sid, data in state['servos'].items()}
        self.assertEqual(state['pose_tolerance_raw'], 30)
        self.assertTrue(state['servo_sample_fresh'])
        self.assertEqual(drives[3]['error_raw'], -28)
        self.assertTrue(drives[3]['settled'])
        self.assertEqual(drives[4]['write_count'], 2)
        self.assertTrue(drives[4]['settled'])
        self.assertTrue(drives[5]['confirmed'])
        self.assertFalse(drives[5]['settled'])
        self.assertEqual([list(frame) for frame in self.sim.frames], [list(SERVO_IDS), [4]])
        w.emergency_button.click()
        self.wait_for(lambda: not w._stop_pending)
        self.assertTrue(all(v['drive'] is None for v in w.api_state.status()['servos'].values()))

    def test_elbow_outside_limit_is_not_settled_or_repeated(self):
        self.connect_resting_arm()
        w = self.window
        w.api_server.start(0)
        self.sim.positions[4] = 3098
        self.post_ai('servo/4/move', {'position': 3070, 'speed': 24, 'acceleration': 2})
        self.wait_for(lambda: w.multi_current_labels[4].text() == '3098')
        prev = w._last_snapshot
        self.wait_for(lambda: w._last_snapshot is not prev)
        self.assertEqual(w.api_state.status()['servos']['4']['drive'], {
            'target_raw': 3070, 'write_count': 1, 'confirmed': True, 'error_raw': 28, 'settled': False})
        self.assertEqual(len(self.sim.frames), 1)

    def test_no_third_write_if_goal_register_keeps_disagreeing(self):
        self.connect()
        w = self.window
        def drop_four(packet):
            self.sim.miss_once.add(4)
            return self.sim.write(packet)
        self.port.writePort.side_effect = drop_four
        w.move_requested.emit(4, 1790, 200, 20, 'lost')
        self.wait_for(lambda: '预期 1790' in w.message_label.text())
        drive = w.api_state.status()['servos']['4']['drive']
        self.assertEqual(drive['write_count'], 2)
        self.assertFalse(drive['confirmed'] or drive['settled'])
        self.assertEqual(self.sim.frames, [{4: (1790, 200, 20)}] * 2)

    def test_baseline_needs_two_fresh_verified_stationary_samples(self):
        state = DashboardState()
        state.set_servo_connection(True, 'fake-port', 'connected')
        state.set_servo_limits(self.window.limit_store.all())
        state.set_joint_test_profiles([{'servo_id': 4, 'baseline_positions': {str(i): 1800 for i in SERVO_IDS}}])
        state.set_joint_test_phase(4, 'restoring', '')
        for i in SERVO_IDS:
            state.set_drive_check(i, 1800, 1, True)
        sample = {i: {'position': 1800, 'moving': 0, 'speed': 0} for i in SERVO_IDS}
        sample[4]['position'] = 1828
        def settled():
            return state.status()['servos']['4']['drive']['settled']
        for bad in ({'moving': 1}, {'speed': 1}, {'error': 'timeout'}, {'position': None}):
            state.set_servo_snapshot({**sample, 4: {**sample[4], **bad}})
            state.set_servo_snapshot(sample)
            self.assertFalse(settled())
        state.set_drive_check(4, 1800, 1, False)
        state.set_servo_snapshot(sample)
        state.set_servo_snapshot(sample)
        self.assertFalse(settled())
        state.set_drive_check(4, 1800, 1, True)
        stamp = time.monotonic() - 0.1
        state.set_servo_snapshot(sample, stamp)
        state.set_servo_snapshot(sample, stamp)
        self.assertFalse(settled())
        self.assertEqual(state.joint_test(4)['phase'], 'restoring')
        state.set_servo_snapshot(sample)
        self.assertTrue(settled())
        self.assertEqual(state.joint_test(4)['phase'], 'baseline_restored')
        with patch('rua.api.time.monotonic', return_value=stamp + 3):
            self.assertFalse(settled())
            self.assertFalse(state.status()['servo_sample_fresh'])

    def test_animation_manual_takeover_and_send_uses_goals(self):
        self.sim.positions = dict.fromkeys(SERVO_IDS, 1700)
        self.connect()
        w = self.window
        w.api_server.start(0)
        goals = dict.fromkeys(SERVO_IDS, 1900)
        self.post_ai('pose/move', {'positions': goals, 'speed': 50})
        self.wait_for(lambda: 1700 < w.multi_sliders[3].value() < 1900)
        w.servo_combo.setCurrentIndex(w.servo_combo.findData(3))
        self.assertEqual(w.position_slider.value(), w.multi_sliders[3].value())
        self.assertEqual(w.position_spin.value(), 1900)
        # Grab the handle without moving: an estimate must not become the goal.
        w.position_slider.setSliderDown(True)
        w.position_slider.setSliderDown(False)
        self.assertEqual(w.position_slider.value(), 1900)
        w.multi_sliders[2].setSliderDown(True)
        w.multi_sliders[2].setValue(1833)
        w.multi_sliders[2].setSliderDown(False)
        self.assertEqual(w.multi_spins[2].value(), 1833)
        self.assertLess(w.multi_sliders[4].value(), 1900)
        self.assertEqual(len(self.sim.frames), 1)
        w.multi_send_button.click()
        self.wait_for(lambda: len(self.sim.frames) == 2)
        self.assertFalse(w._preview_timer.isActive())
        self.assertEqual({sid: p[0] for sid, p in self.sim.frames[1].items()}, {**goals, 2: 1833})

    def check_camera_previews(self, color):
        frame = QImage(16, 12, QImage.Format.Format_RGB32)
        frame.fill(color)
        for camera in (self.window.front_camera, self.window.side_camera):
            camera.show_frame(frame, b'')
            self.assertTrue(camera.preview.isVisible())
            self.assertEqual(camera.preview.pixmap().toImage().pixelColor(0, 0), QColor(color))

    def test_ai_single_retarget_and_keyboard_takeover_without_telemetry(self):
        self.connect()
        w = self.window
        w.api_server.start(0)
        w.multi_spins[3].setValue(1750)
        self.post_ai('servo/1/move', {'position': 1990, 'speed': 200})
        self.wait_for(lambda: w.multi_sliders[1].value() > 1640)
        self.assertEqual(w.multi_current_labels[1].text(), '—')
        self.assertEqual(w.multi_spins[3].value(), 1750)
        self.post_ai('servo/1/move', {'position': 1600, 'speed': 40})
        self.assertGreater(w.multi_sliders[1].value(), 1600)
        spin = w.multi_spins[1]
        spin.setFocus()
        spin.selectAll()
        QTest.keyClicks(spin, '1789')
        QTest.keyClick(spin, Qt.Key.Key_Return)
        QTest.qWait(70)
        self.assertEqual(w.multi_sliders[1].value(), 1789)
        self.assertFalse(w._preview_timer.isActive())
        self.assertEqual(len(self.sim.frames), 2)

    def test_emergency_cuts_ai_and_cancels_pending_retry(self):
        self.connect()
        w = self.window
        first_key = w.api_server.start(0)
        original_session = w.api_bridge._session
        self.sim.miss_once.add(1)
        reading, resume = threading.Event(), threading.Event()
        def delayed_read(packet):
            if packet[4:7] == [INST_READ, 40, 4]:
                reading.set()
                resume.wait(2)
            return self.sim.write(packet)
        self.port.writePort.side_effect = delayed_read
        with ThreadPoolExecutor(1) as pool:
            request = pool.submit(w.api_bridge.move_pose, dict.fromkeys(SERVO_IDS, 1950), 200, 20)
            try:
                self.wait_for(lambda: reading.is_set() and w._preview_timer.isActive())
                self.check_camera_previews(Qt.GlobalColor.red)
                w.move_requested.emit(4, 1810, 200, 20, 'queued')
                w.emergency_button.click()
                self.assertFalse(w._preview_timer.isActive())
                self.assertEqual(w.position_slider.value(), w.position_spin.value())
                for i in SERVO_IDS:
                    self.assertEqual(w.multi_sliders[i].value(), w.multi_spins[i].value())
                self.assertFalse(w.api_server.running)
                self.assertIsNone(w.api_server.token)
                self.assertFalse(request.result(timeout=1)[0])
            finally:
                resume.set()
        self.wait_for(lambda: not w._stop_pending)
        self.confirm.assert_not_called()
        self.bus.release_all.assert_called_once()
        self.assertTrue(all(self.sim.goals[i][0] == 0 for i in SERVO_IDS))
        self.assertIn('读回为 0', w.stop_status.text())
        self.assertFalse(w.move_button.isEnabled() or w.multi_send_button.isEnabled() or w.hold_button.isEnabled())
        self.check_camera_previews(Qt.GlobalColor.green)
        w.hold_requested.emit('blocked')
        w.pose_move_requested.emit(dict.fromkeys(SERVO_IDS, 1625), 180, 20, 'blocked')
        w.reset_button.click()
        self.assertFalse(w.api_server.running)
        self.assertNotEqual(w.api_server.start(0), first_key)
        self.assertFalse(w.api_bridge.move_servo(1, 1700, 200, 20, session=original_session)[0])
        QTest.qWait(100)
        self.assertEqual(len(self.sim.frames), 1)
        self.assertTrue(all(self.sim.goals[i][0] == 0 for i in SERVO_IDS))

    def test_second_stop_overrides_queued_reset(self):
        self.connect()
        w = self.window
        reading, resume = threading.Event(), threading.Event()

        def delayed_sample(packet):
            if packet[4:6] == [INST_READ, 56]:
                reading.set()
                resume.wait(2)
            return self.sim.write(packet)

        self.port.writePort.side_effect = delayed_sample
        w.emergency_button.click()
        try:
            self.wait_for(lambda: not w._stop_pending and reading.is_set())
            # While the bus is still reading, queue reset, motion and a new stop.
            w.reset_button.click()
            w.move_requested.emit(1, 1800, 200, 20, 'queued-after-reset')
            w.emergency_button.click()
        finally:
            resume.set()
        self.wait_for(lambda: not w._stop_pending)
        self.assertEqual(self.bus.release_all.call_count, 2)
        self.assertFalse(self.sim.frames)
        self.assertTrue(w._estopped)
        w.reset_button.click()
        w.move_button.click()
        self.wait_for(lambda: len(self.sim.frames) == 1)

    def test_esc_reports_unconfirmed_and_allows_release_retry(self):
        self.connect()
        w = self.window
        self.sim.goals = dict.fromkeys(SERVO_IDS, (1, 20, 1700))
        self.sim.stuck_enabled.add(2)
        self.sim.offline.add(5)
        w.speed_spin.setFocus()
        QTest.keyClick(w.speed_spin, Qt.Key.Key_Escape)
        self.wait_for(lambda: w._estopped and not w._stop_pending)
        self.assertIn('ID 2', w.stop_status.text())
        self.assertIn('ID 5', w.stop_status.text())
        self.assertIn('未确认', w.stop_status.text())
        self.assertEqual(self.sim.goals[6][0], 0)
        self.sim.stuck_enabled.clear()
        self.sim.offline.clear()
        w.emergency_button.click()
        self.wait_for(lambda: not w._stop_pending)
        self.assertIn('读回为 0', w.stop_status.text())
        self.assertTrue(w._estopped)

    def connect_resting_arm(self):
        w = self.window
        ranges = [(1600, 2000), (400, 2300), (1000, 3010), (1190, 3070), (980, 2800), (1310, 2930)]
        for sid, (low, high) in zip(SERVO_IDS, ranges):
            w.limit_store.set(sid, low, high)
            w.limit_requested.emit(sid, low, high)
        w.api_state.set_servo_limits(w.limit_store.all())
        self.sim.positions = dict(zip(SERVO_IDS, [1724, 952, 2820, 3117, 946, 1995]))
        self.connect()

    def test_resting_arm_recall_and_repair_only_missing_joints(self):
        self.connect_resting_arm()
        w = self.window
        self.assertEqual(w.multi_current_labels[4].text(), '3117')
        self.assertEqual(w.multi_current_labels[5].text(), '946')
        self.assertEqual((w.multi_spins[4].value(), w.multi_spins[5].value()), (3070, 980))
        self.assertFalse(self.sim.frames)
        for name, values in [('rest', [1724, 948, 2822, 3016, 1008, 1992]),
                             ('standby', [1724, 1030, 2159, 2189, 1924, 2016])]:
            targets = dict(zip(SERVO_IDS, values))
            w.pose_store.save(name, targets, 201, 20)
            w.refresh_pose_combo(name)
            self.assertTrue(w.recall_pose_button.isEnabled())
            self.sim.frames.clear()
            # ID 1 already has the right goal but no torque. ID 2 and 6 receive the first frame.
            self.sim.goals[1] = (0, 20, 1724)
            self.sim.miss_once = {1, 3, 4, 5}
            w.recall_pose_button.click()
            self.wait_for(lambda: '目标和力矩已确认' in w.message_label.text())
            self.assertEqual(self.sim.frames[0], {i: (targets[i], 201, 20) for i in SERVO_IDS})
            self.assertCountEqual(self.sim.frames[1:], [{i: (targets[i], 201, 20)} for i in (1, 3, 4, 5)])
            self.assertEqual([w.multi_spins[i].value() for i in SERVO_IDS], values)
            self.assertIn('已补发 ID 1、3、4、5', w.message_label.text())

    def test_resting_arm_single_and_fast_replacement(self):
        self.connect_resting_arm()
        w = self.window
        w.servo_combo.setCurrentIndex(w.servo_combo.findData(4))
        self.assertEqual(w.position_spin.value(), 3070)
        self.sim.miss_once = {4}
        for goal in (3016, 2189):
            w.position_spin.setValue(goal)
            w.move_button.click()
        self.wait_for(lambda: '2189' in w.message_label.text() and '目标和力矩已确认' in w.message_label.text())
        self.assertEqual([frame[4][0] for frame in self.sim.frames], [3016, 2189])
        self.assertTrue(all(5 not in frame for frame in self.sim.frames))
        w.servo_combo.setCurrentIndex(w.servo_combo.findData(5))
        self.assertEqual(w.position_spin.value(), 980)
        w.position_spin.setValue(1008)
        w.move_button.click()
        self.wait_for(lambda: '1008' in w.message_label.text() and '目标和力矩已确认' in w.message_label.text())
        self.assertEqual(self.sim.goals[5][2], 1008)
        self.assertEqual(self.sim.goals[4][2], 2189)

    def test_resting_arm_multi_and_invalid_commands(self):
        self.connect_resting_arm()
        w = self.window
        w.multi_spins[4].setValue(3016)
        w.multi_spins[5].setValue(1008)
        w.multi_send_button.click()
        self.wait_for(lambda: '目标和力矩已确认' in w.message_label.text())
        self.assertEqual([self.sim.goals[i][2] for i in SERVO_IDS], [1724, 952, 2820, 3016, 1008, 1995])
        w.move_requested.emit(4, 3071, 200, 20, 'bad-single')
        self.wait_for(lambda: '3071' in w.message_label.text())
        w.pose_move_requested.emit({**self.sim.positions, 4: 3016, 5: 979}, 200, 20, 'bad-pose')
        self.wait_for(lambda: 'ID 5' in w.message_label.text() and '超出' in w.message_label.text())
        self.assertEqual(len(self.sim.frames), 1)

    def test_pose_then_new_joint_goal_preserves_other_retries(self):
        self.connect()
        w = self.window
        self.sim.miss_once = {1, 3, 4}
        w.pose_move_requested.emit(dict.fromkeys(SERVO_IDS, 1750), 201, 20, 'old-pose')
        w.move_requested.emit(1, 1870, 200, 20, 'new-single')
        self.wait_for(lambda: self.sim.goals.get(4) == (1, 20, 1750))
        self.assertEqual(self.sim.goals[1], (1, 20, 1870))
        self.assertEqual([list(frame) for frame in self.sim.frames], [list(SERVO_IDS), [1], [3], [4]])

    def test_single_and_multi_edit_without_feedback(self):
        self.sim.offline.update(SERVO_IDS)
        self.connect()
        w = self.window
        w.multi_sliders[5].setValue(1855)
        w.position_spin.setFocus()
        w.position_spin.selectAll()
        QTest.keyClicks(w.position_spin, '1637')
        w.move_button.click()
        self.wait_for(lambda: self.sim.frames)
        self.assertEqual(self.sim.frames[0][1][0], 1637)
        self.assertEqual([w.multi_spins[i].value() for i in SERVO_IDS], [1637, 1600, 1600, 1600, 1855, 1600])
        self.assertEqual(w.multi_sliders[1].value(), 1637)
        self.assertEqual(w.multi_current_labels[1].text(), '—')
        for sid, digits in [(2, '1722'), (3, '1833'), (6, '1966')]:
            spin = w.multi_spins[sid]
            spin.setFocus()
            spin.selectAll()
            QTest.keyClicks(spin, digits[:2])
            w.update_servo_table(w._last_snapshot)
            self.assertEqual(spin.text(), digits[:2])
            QTest.keyClicks(spin, digits[2:])
            if sid == 2:
                QTest.keyClick(spin, Qt.Key.Key_Return)
            elif sid == 3:
                w.multi_spins[4].setFocus()
            else:
                w.multi_send_button.click()
            self.assertEqual(w.multi_sliders[sid].value(), int(digits))
        self.wait_for(lambda: '未收到有效回包：ID 1、2、3、4、5、6' in w.message_label.text())
        self.assertEqual(len(self.sim.frames), 2)
        targets = [(sid, params[0]) for sid, params in self.sim.frames[-1].items()]
        self.assertEqual(targets, list(zip(SERVO_IDS, [1637, 1722, 1833, 1600, 1855, 1966])))
        w.disconnect_button.click()
        self.wait_for(lambda: w.connect_button.isEnabled())
        self.assert_released_before_close()
        self.warning.assert_not_called()
        self.close_window()
        self.assert_released_before_close()

    def test_real_poll_during_edit_and_cancel(self):
        self.connect()
        w = self.window
        spin = w.multi_spins[4]
        spin.setFocus()
        spin.selectAll()
        QTest.keyClicks(spin, '17')
        self.sim.positions = dict.fromkeys(SERVO_IDS, 1876)
        self.wait_for(lambda: w.multi_current_labels[4].text() == '1876')
        self.assertEqual(spin.text(), '17')
        self.assertEqual(w.multi_spins[3].value(), 1876)
        QTest.keyClicks(spin, '54')
        QTest.keyClick(spin, Qt.Key.Key_Return)
        self.sim.positions = dict.fromkeys(SERVO_IDS, 1895)
        self.wait_for(lambda: w.multi_current_labels[4].text() == '1895')
        self.assertEqual(w.multi_sliders[4].value(), 1754)
        self.assertEqual(spin.value(), 1754)
        self.confirm.return_value = QMessageBox.StandardButton.No
        w.disconnect_button.click()
        w.close()
        self.assertTrue(w.isVisible() and w.api_state.is_servo_connected())
        self.assertEqual(self.bus.mock_calls, [])

    def test_close_reports_all_unconfirmed_ids(self):
        self.connect()
        self.sim.release_errors = {2: None, 3: OSError('serial error'), 5: 8}
        self.close_window()
        self.assert_released_before_close()
        self.warning.assert_called_once()
        text = self.warning.call_args.args[2]
        for sid in SERVO_IDS:
            self.assertEqual(f'ID {sid}' in text, sid in (2, 3, 5))

    def test_failed_connection_does_not_release(self):
        self.port.setBaudRate.return_value = False
        self.window.connect_button.click()
        self.wait_for(lambda: self.window.connect_button.isEnabled())
        self.close_window()
        self.assertEqual(self.bus.mock_calls, [call.close()])
        self.confirm.assert_not_called()


if __name__ == '__main__':
    unittest.main()
