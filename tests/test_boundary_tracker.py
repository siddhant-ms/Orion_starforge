from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from taurus.config import provisional_config
from taurus.tracking.boundary_tracker import BoundaryPanTiltController, classify_boundary_zone


class BoundaryTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = provisional_config()
        self.cfg.invert_pan = False
        self.cfg.invert_tilt = False
        self.ctrl = BoundaryPanTiltController(config=self.cfg, sender=None)

    def test_zone_classification_corners_and_edges(self) -> None:
        self.assertEqual(classify_boundary_zone(640, 360, 1280, 720), "CENTER")
        self.assertEqual(classify_boundary_zone(1200, 60, 1280, 720), "TOP_RIGHT")
        self.assertEqual(classify_boundary_zone(80, 60, 1280, 720), "TOP_LEFT")
        self.assertEqual(classify_boundary_zone(80, 680, 1280, 720), "BOTTOM_LEFT")
        self.assertEqual(classify_boundary_zone(1200, 680, 1280, 720), "BOTTOM_RIGHT")
        self.assertEqual(classify_boundary_zone(640, 40, 1280, 720), "TOP")
        self.assertEqual(classify_boundary_zone(50, 360, 1280, 720), "LEFT")

    def test_top_right_boundary_and_frame_exit_pursuit_is_pan_only_by_default(self) -> None:
        # Inside center -> no trigger
        d0 = self.ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=(640, 360), ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.0)
        self.assertIsNone(d0)

        # Pure vertical TOP edge -> ZERO trigger (dynamic tilt disabled!)
        d_top = self.ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=(640, 40), ball_vel=(0, -200), frame_w=1280, frame_h=720, now=1.05)
        self.assertIsNone(d_top)

        # Moves into top-right boundary margin -> pan-only trigger (+pan, 0 tilt)
        d1 = self.ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=(1180, 75), ball_vel=(350, -200), frame_w=1280, frame_h=720, now=1.1)
        self.assertIsNotNone(d1)
        assert d1 is not None
        self.assertEqual(d1.event, "ball_in_boundary_zone")
        self.assertEqual(d1.zone, "TOP_RIGHT")
        self.assertGreater(d1.d_pan_deg, 0.0)
        self.assertEqual(d1.d_tilt_deg, 0.0)

        # Leaves frame (1st missing frame waits to avoid 1-frame flicker; 2nd triggers pan-only pursuit!)
        self.assertIsNone(self.ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=None, ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.15))
        d2 = self.ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=None, ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.20)
        self.assertIsNotNone(d2)
        assert d2 is not None
        self.assertEqual(d2.event, "ball_exited_boundary")
        self.assertEqual(d2.zone, "TOP_RIGHT")
        self.assertGreater(d2.d_pan_deg, 0.0)
        self.assertEqual(d2.d_tilt_deg, 0.0)
        self.assertEqual(d2.step_index, 1)

        # Ball re-enters center -> pursuit resets cleanly
        d3 = self.ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=(640, 360), ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.40)
        self.assertIsNone(d3)

    def test_invert_polarity_flips_trigger_signs(self) -> None:
        self.ctrl.invert_pan = True
        self.ctrl.invert_tilt = True
        d = self.ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=(1200, 50), ball_vel=(0, 0), frame_w=1280, frame_h=720, now=2.0)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertLess(d.d_pan_deg, 0.0)
        self.assertEqual(d.d_tilt_deg, 0.0)

    def test_exit_only_mode_never_moves_in_frame_and_only_turns_on_exit(self) -> None:
        ctrl = BoundaryPanTiltController(config=self.cfg, sender=None, exit_only=True)

        # Even near the edge while still visible -> ZERO movement (anti-jitter!)
        for t in (1.0, 1.05, 1.10, 1.15):
            self.assertIsNone(
                ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=(1210, 80), ball_vel=(400, -180), frame_w=1280, frame_h=720, now=t)
            )

        # 1-2 missing frames (flicker) -> still ZERO movement
        self.assertIsNone(ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=None, ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.20))
        self.assertIsNone(ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=None, ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.24))

        # 3rd missing frame -> clean single pan-only exit turn toward TOP_RIGHT (no tilt)
        d = ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=None, ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.28)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertEqual(d.event, "ball_exited_boundary")
        self.assertEqual(d.zone, "TOP_RIGHT")
        self.assertGreater(d.d_pan_deg, 0.0)
        self.assertEqual(d.d_tilt_deg, 0.0)

        # Cooldown suppresses rapid repeat triggers immediately after step 1
        self.assertIsNone(ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=None, ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.40))

    def test_exit_only_ignores_midframe_occlusion(self) -> None:
        ctrl = BoundaryPanTiltController(config=self.cfg, sender=None, exit_only=True)
        self.assertIsNone(ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=(640, 360), ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.0))
        # Disappearing dead-center with zero velocity must NOT trigger a random servo turn
        for i in range(5):
            self.assertIsNone(ctrl.update(locked_id="BALL_1_YELLOW", ball_pos=None, ball_vel=(0, 0), frame_w=1280, frame_h=720, now=1.1 + i * 0.1))


if __name__ == "__main__":
    unittest.main()
