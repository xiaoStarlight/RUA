"""Feedback and actuator constraints for a single cube trial, without hardware."""

import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_auto_hover import EST, LIMITS, RAW, measurement
from test_servo_viewer import SimulatedBus
from rua.box import check_transfer_view
from rua.hardware import SERVO_IDS
from rua.hover_drive import HoverDrive
from rua.pick_control import PickController, local_step


def sample(height, position=1660, goal=1645, load=1084, current=0, red=25., gap=25., lag=(21, 17)):
    raw = [position, *RAW[1:]]
    state = dict(raw=raw, goals=[goal, *RAW[1:]], telemetry=[dict(load=load, current=current)])
    state['goals'][3] -= lag[0]
    state['goals'][4] -= lag[1]
    view = dict(measurement(raw), visual_heights_mm=[height, height+1], clearance_mm=height-25.,
                gap_mm=gap, tilt_deg=18., red_height_mm=red)
    return view, state


def controller(phase='close', offset=16.):
    ctrl = PickController(EST, [-offset, 0., 25.], LIMITS)
    ctrl.open_goal = RAW[0]
    ctrl.enter(phase)
    return ctrl


class PickTests(unittest.TestCase):
    def test_occluded_fixed_camera_uses_tray_evidence_during_transfer(self):
        reference = SimpleNamespace(corner_ids=np.arange(12), corners_px=np.arange(24).reshape(12, 2))
        view = dict(rim_match=.8, fixed_rim_match=.65, pose_source='local_fk')
        for n in (0, 2, 5):
            side = SimpleNamespace(corner_ids=reference.corner_ids[:n], corners_px=reference.corners_px[:n])
            check_transfer_view(reference, side, view)
            with self.assertRaises(ValueError):
                check_transfer_view(reference, side, dict(view, rim_match=0.))
        side.corners_px = side.corners_px + 4
        with self.assertRaisesRegex(ValueError, '位移'):
            check_transfer_view(reference, side, view)

    def test_start_with_half_closed_gripper_opens_in_place_then_loads_elbow(self):
        c = controller('start')
        for pos in range(1654, 1790, 16):
            view, state = sample(44., pos, pos, 0, lag=(0, 0))
            plan = c.plan(dict(view, delta_xy_mm=[10., -58.]), state)
            self.assertEqual(plan['phase'], 'prepare')
            self.assertEqual(plan['increment'][1:], [0]*5)
            self.assertTrue(0 < plan['increment'][0] <= 16)
        view, state = sample(44., 1786, 1790, 0, gap=39., lag=(0, 0))
        plan = c.plan(dict(view, delta_xy_mm=[5., -58.]), state)
        self.assertEqual(plan['phase'], 'elbow')

    def test_reversal_preloads_elbow_and_shoulder_before_wrist(self):
        c = controller()
        for i in range(4):
            plan = c.plan(*sample(11., lag=(5*i, 5*i)))
            self.assertEqual(plan['phase'], 'prelift')
            self.assertEqual(plan['increment'][:3], [0, 0, 0])
            self.assertEqual(plan['increment'][3], -5)
        self.assertEqual(c.plan(*sample(11.))['phase'], 'trial')

    def test_down_stays_above_paper_and_requires_space_for_both_fingers(self):
        view, state = sample(14., RAW[0], RAW[0], 0, gap=40.)
        plan = controller('down').plan(view, state)
        self.assertTrue(0 < plan['predicted_mm'][2] < 3)
        self.assertEqual(sum(plan['increment'][2:5]), 0)
        with self.assertRaisesRegex(ValueError, '两指'):
            controller('down', 10.).plan(view, state)
        with self.assertRaisesRegex(ValueError, '指尖高度'):
            local_step(EST, dict(view, visual_heights_mm=[8, 9]), RAW, LIMITS, 'down', np.r_[0., 0., 2.])
        plan = controller('down').plan(*sample(11., RAW[0], RAW[0], 0, gap=40.))
        self.assertEqual(plan['increment'], [-16, 0, 0, 0, 0, 0])

    def test_only_loaded_contact_at_cube_width_allows_lift(self):
        for change in [{}, dict(load=0, current=-3)]:
            plan = controller().plan(*sample(11., **change))
            self.assertEqual(plan['phase'], 'trial')
            self.assertLess(plan['predicted_mm'][2], 0)
            self.assertEqual(plan['increment'][0], 0)
        for change in [dict(load=1024), dict(goal=1657)]:
            self.assertEqual(controller().plan(*sample(11., **change))['phase'], 'close')
        for change in [dict(load=1195), dict(current=22), dict(position=1632, goal=1630, load=0), dict(gap=33.)]:
            c = controller()
            plan = c.plan(*sample(11., **change))
            self.assertEqual(plan['phase'], 'open')
            self.assertGreater(plan['increment'][0], 0)
            self.assertIsNone(c.grip)

    def test_trial_needs_two_matching_depth_frames_then_lowers_before_opening(self):
        for probes, success in [([37., None, 38.], True), ([25., 25., 25.], False),
                                ([25., None, 49.], False), ([None, 37., None], False)]:
            c = controller()
            for height in [11., 14., 17., 20.]:
                self.assertEqual(c.plan(*sample(height))['phase'], 'trial')
            for red in probes[:2]:
                self.assertIsNone(c.plan(*sample(23., red=red)))
            plan = c.plan(*sample(23., red=probes[2], lag=(7, 6)))
            self.assertEqual(c.confirmed, success)
            self.assertEqual(plan['phase'], 'lower')
            self.assertGreater(plan['predicted_mm'][2], 0.)
            for height in [20., 17., 14.]:
                self.assertEqual(c.plan(*sample(height))['phase'], 'lower')
            self.assertEqual(c.plan(*sample(12.))['phase'], 'open')

    def test_slipping_grip_aborts_lift_and_releases_near_surface(self):
        c = controller()
        c.plan(*sample(11.))
        self.assertEqual(c.plan(*sample(14., position=1647))['phase'], 'prelower')
        self.assertEqual(c.plan(*sample(12., position=1647))['phase'], 'open')
        self.assertFalse(c.confirmed)

    def test_retreat_checks_cube_return_independently(self):
        for probes, expected in [([25., None, 26.], True), ([40., 39., 25.], False)]:
            c = controller('open')
            self.assertEqual(c.plan(*sample(13., RAW[0], RAW[0], 0, gap=40.))['phase'], 'retreat')
            for h in range(17, 60, 4):
                c.plan(*sample(h, RAW[0], RAW[0], 0, gap=40.))
            for red in probes:
                self.assertIsNone(c.plan(*sample(61., RAW[0], RAW[0], 0, gap=40., red=red)))
            self.assertEqual(c.phase, 'done')
            self.assertEqual(c.returned, expected)

    def test_placement_needs_lift_evidence_then_overhead_alignment_and_rim(self):
        for lifted in [False, True]:
            c = controller()
            c.box = dict(target_xy_mm=np.array([-85., 100.]), transport_height_mm=89.,
                         release_height_mm=34., floor_mm=4.)
            for height in [11., 14., 17., 20., 23., 23., 23.]:
                plan = c.plan(*sample(height, goal=1640, red=37. if lifted else 25.))
            self.assertEqual(plan['phase'], 'raise_block' if lifted else 'prelower')
            self.assertEqual(c.transferring, lifted)
        for h in range(27, 90, 4):
            plan = c.plan(*sample(h, goal=1640))
        self.assertEqual(plan['phase'], 'carry')
        self.assertEqual(plan['increment'][0], 0)
        view, state = sample(89., goal=1640)
        view['pad_midpoint_xy_mm'] = c.box['target_xy_mm']
        c.previous = None
        with self.assertRaisesRegex(ValueError, '盒口'):
            c.plan(view, state)
        plan = c.plan(dict(view, rim_match=.8), state)
        self.assertEqual(plan['phase'], 'prelower')
        for h in range(85, 32, -4):
            view, state = sample(h, goal=1640, lag=(5, 3))
            plan = c.plan(dict(view, rim_match=.8, held_area_px=7600., pad_midpoint_xy_mm=c.box['target_xy_mm']), state)
        self.assertEqual(plan['phase'], 'open')

    def test_confirm_box_only_after_retraction_with_red_inside_opening(self):
        for area, depth, expected in [(1800, 29., True), (0, 29., False), (1800, 96., False), (7800, None, False)]:
            c = controller('recheck')
            c.transferring = True
            c.box = dict(floor_mm=4.)
            view, state = sample(88., RAW[0], RAW[0], 0, red=depth, gap=40.)
            for _ in range(3):
                c.plan(dict(view, inside_area_px=area, held_area_px=area, rim_match=.75), state)
            self.assertEqual(c.placed, expected)

    def test_empty_hand_stops_clear_of_rim_and_checks_separation_without_depth(self):
        for red_area, expected in [(4568., True), (7300., False)]:
            c = controller('retreat')
            c.transferring = True
            c.box = dict(floor_mm=4., retreat_height_mm=62.)
            c.release_area = 7645.
            view, state = sample(63.5, 1785, 1790, 32, red=None, gap=38.7)
            state['goals'][4] = state['raw'][4]-42
            for _ in range(3):
                plan = c.plan(dict(view, inside_area_px=2883., held_area_px=red_area, rim_match=.94), state)
                self.assertIsNone(plan)
            self.assertEqual(c.placed, expected)

    def test_serial_worker_rejects_mixed_grip_motion_and_unknown_phases(self):
        from scservo_sdk.sms_sts import sms_sts
        for phase, grip, pitch, valid in [('close', -16, 0, True), ('open', -8, 0, False),
                                          ('close', -8, 1, False), ('close', -17, 0, False),
                                          ('approach', 0, 12, True), ('down', 0, 12, False),
                                          ('trial', -8, 0, False), ('other', 0, 0, False)]:
            with self.subTest(phase=phase, grip=grip, pitch=pitch), patch('scservo_sdk.port_handler.PortHandler') as p:
                port = p.return_value
                port.is_using = False
                sim = SimulatedBus(port)
                sim.positions.update(dict(zip(SERVO_IDS, RAW)))
                drive = HoverDrive(LIMITS, {}, pick=True)
                drive.servo_handler = sms_sts(port)
                drive.dispatch(dict(raw=RAW, previous=None, targets=None, phase='hold', captured_at=time.time()))
                self.assertEqual(len(sim.frames), 1)
                targets = RAW.copy()
                targets[0] += grip
                targets[2] += pitch
                if phase == 'other':
                    targets[5] += 3
                drive.dispatch(dict(raw=RAW, previous=RAW, targets=targets, phase=phase, captured_at=time.time()))
                self.assertEqual(len(sim.frames), 2 if valid else 1)
