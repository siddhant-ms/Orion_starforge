"""Unit tests for the minimal deadband StableBallTracker (no exit-follow, no return-home, no search)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from taurus.tracking.stable_tracker import (
    DEFAULT_CONFIG_PATH,
    StableBallTracker,
    StableTrackerConfig,
    TrackerState,
    draw_tracker_overlay,
    load_stable_tracker_config,
)

W, H = 1280, 720
DT = 1.0 / 30.0


def _make_cfg(**overrides) -> StableTrackerConfig:
    cfg = load_stable_tracker_config(DEFAULT_CONFIG_PATH)
    cfg.invert_pan = False
    cfg.invert_tilt = False
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class DeadbandBallTrackerTests(unittest.TestCase):
    def test_config_loads_exact_deadband_and_limits(self) -> None:
        cfg = load_stable_tracker_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(cfg.confirm_frames, 2)
        self.assertEqual(cfg.deadband_width_fraction, 0.30)
        self.assertEqual(cfg.deadband_height_fraction, 0.50)
        self.assertEqual(cfg.deadband_inner_fraction, 0.80)
        self.assertEqual(cfg.outside_confirm_frames, 2)
        self.assertEqual(cfg.min_move_deg, 1.5)
        self.assertEqual(cfg.max_step_deg, 3.5)
        self.assertFalse(cfg.enable_tilt_tracking)
        self.assertTrue(cfg.detach_pan_when_idle)
        self.assertTrue(cfg.detach_tilt_when_idle)
        self.assertTrue(cfg.one_servo_at_a_time)

    def test_empty_scene_two_minutes_zero_movement(self) -> None:
        tracker = StableBallTracker(_make_cfg())
        t = 0.0
        # 2 full minutes at 30 fps = 3600 frames -> ZERO movement!
        for _ in range(3600):
            self.assertIsNone(tracker.update(balls=[], frame_w=W, frame_h=H, now=t))
            t += DT
        self.assertEqual(tracker.state, TrackerState.IDLE)
        self.assertEqual(tracker.snapshot().pan_deg, 0.0)
        self.assertEqual(tracker.snapshot().tilt_deg, 0.0)

    def test_ball_requires_5_consecutive_frames_before_any_movement(self) -> None:
        tracker = StableBallTracker(
            _make_cfg(confirm_frames=5, outside_confirm_frames=3, step_interval_s=0.01, pos_alpha=1.0)
        )
        t = 1.0
        # 4 frames far outside deadband -> still confirming -> ZERO movement
        for _ in range(4):
            self.assertIsNone(tracker.update(ball_pos=(1150.0, 360.0), frame_w=W, frame_h=H, now=t))
            self.assertEqual(tracker.state, TrackerState.IDLE)
            t += DT

        # 1 missing frame resets confirmation count back to 0!
        self.assertIsNone(tracker.update(ball_pos=None, frame_w=W, frame_h=H, now=t))
        self.assertEqual(tracker.snapshot().confirm_count, 0)
        t += DT

        # 5 consecutive frames at (1150, 360): frames 1..4 confirm, frame 5 = outside #1,
        # frame 6 = outside #2, frame 7 = outside #3 -> first smooth move!
        for _ in range(6):
            self.assertIsNone(tracker.update(ball_pos=(1150.0, 360.0), frame_w=W, frame_h=H, now=t))
            t += DT
        cmd = tracker.update(ball_pos=(1150.0, 360.0), frame_w=W, frame_h=H, now=t)
        self.assertIsNotNone(cmd)
        assert cmd is not None
        self.assertEqual(cmd.axis, "pan")
        self.assertGreater(cmd.d_pan_deg, 2.0)
        self.assertEqual(cmd.d_tilt_deg, 0.0)

    def test_ball_held_in_centre_deadband_zero_movement(self) -> None:
        tracker = StableBallTracker(_make_cfg(step_interval_s=0.01, pos_alpha=1.0))
        t = 1.0
        # 30% W x 50% H = [448..832] x [180..540] -> ZERO movement anywhere inside!
        points = [(640, 360)] * 6 + [(520, 260), (460, 200), (580, 300), (720, 420), (820, 520), (740, 360), (640, 360)]
        for x, y in points:
            self.assertIsNone(tracker.update(ball_pos=(float(x), float(y)), frame_w=W, frame_h=H, now=t))
            t += 0.05
        self.assertEqual(tracker.state, TrackerState.CENTERED)

    def test_off_centre_smooth_correction_no_back_and_forth_and_stops_inside_inner_80(self) -> None:
        cfg = _make_cfg(step_interval_s=0.01, pos_alpha=1.0)
        tracker = StableBallTracker(cfg)
        px_per_deg_x = W / cfg.fov_h_deg
        t = 1.0

        # Confirm 5 frames in centre
        for _ in range(5):
            self.assertIsNone(tracker.update(ball_pos=(640.0, 360.0), frame_w=W, frame_h=H, now=t))
            t += DT

        # Move ball off-centre right to x=960 (outside deadband > 832); simulate camera panning right
        x = 960.0
        # First step close enough to avoid jump rejection
        tracker.update(ball_pos=(800.0, 360.0), frame_w=W, frame_h=H, now=t)
        t += DT

        cmds = []
        for _ in range(30):
            cmd = tracker.update(ball_pos=(x, 360.0), frame_w=W, frame_h=H, now=t)
            if cmd is not None:
                cmds.append(cmd)
                # Camera pans right by cmd.d_pan_deg -> ball shifts left in image
                x -= cmd.d_pan_deg * px_per_deg_x
            t += 0.05

        self.assertGreater(len(cmds), 0)
        # All pan moves must be strictly positive (NO back-and-forth oscillation!)
        self.assertTrue(all(c.d_pan_deg > 0.0 and c.d_tilt_deg == 0.0 for c in cmds))
        # Final ball position is comfortably inside inner 80% of deadband (<= 640 + 153.6 = 793.6)
        self.assertLessEqual(abs(x - 640.0), 0.5 * 0.30 * 0.80 * W + 1.0)
        self.assertEqual(tracker.state, TrackerState.CENTERED)

    def test_ball_removed_stops_immediately_and_stays_at_current_position(self) -> None:
        tracker = StableBallTracker(_make_cfg(step_interval_s=0.01, pos_alpha=1.0))
        t = 1.0
        # Confirm and nudge camera right to pan > 0
        for _ in range(5):
            tracker.update(ball_pos=(640.0, 360.0), frame_w=W, frame_h=H, now=t)
            t += DT
        tracker.update(ball_pos=(800.0, 360.0), frame_w=W, frame_h=H, now=t)
        t += DT
        for _ in range(6):
            tracker.update(ball_pos=(980.0, 360.0), frame_w=W, frame_h=H, now=t)
            t += 0.05
        pan_when_removed = tracker.snapshot().pan_deg
        self.assertGreater(pan_when_removed, 0.0)

        # Remove ball completely (even after 10 seconds!) -> ZERO commands, stays at exact same pose!
        for _ in range(300):
            self.assertIsNone(tracker.update(ball_pos=None, frame_w=W, frame_h=H, now=t))
            t += DT
        self.assertEqual(tracker.state, TrackerState.IDLE)
        self.assertEqual(tracker.snapshot().pan_deg, pan_when_removed)

    def test_pan_only_default_never_tilts_for_vertical_ball(self) -> None:
        tracker = StableBallTracker(_make_cfg(step_interval_s=0.01, pos_alpha=1.0))
        t = 1.0
        # Ball near very top edge (y=60) and horizontally centered -> ZERO movement (pan-only!)
        for _ in range(15):
            self.assertIsNone(tracker.update(ball_pos=(640.0, 60.0), frame_w=W, frame_h=H, now=t))
            t += 0.05
        self.assertEqual(tracker.snapshot().tilt_deg, 0.0)
        self.assertEqual(tracker.snapshot().tilt_outside_frames, 0)

        # Ball in top-right corner -> ONLY pan moves, tilt remains 0.0
        cmd = None
        for _ in range(10):
            c = tracker.update(ball_pos=(1050.0, 60.0), frame_w=W, frame_h=H, now=t)
            if c is not None:
                cmd = c
            t += 0.05
        self.assertIsNotNone(cmd)
        assert cmd is not None
        self.assertEqual(cmd.axis, "pan")
        self.assertGreater(cmd.d_pan_deg, 0.0)
        self.assertEqual(cmd.d_tilt_deg, 0.0)
        self.assertEqual(tracker.snapshot().tilt_deg, 0.0)

    def test_corrections_under_2_deg_ignored_and_invert_flags_work(self) -> None:
        # Very low kp -> correction < 2 deg -> ignored
        tracker_small = StableBallTracker(_make_cfg(kp_pan=0.05, step_interval_s=0.01, pos_alpha=1.0))
        t = 1.0
        for _ in range(12):
            self.assertIsNone(tracker_small.update(ball_pos=(860.0, 360.0), frame_w=W, frame_h=H, now=t))
            t += 0.05

        # Inverted pan flips sign of pan step when ball is right of deadband (x=1100)
        tracker_inv = StableBallTracker(_make_cfg(invert_pan=True, step_interval_s=0.01, pos_alpha=1.0))
        t = 1.0
        for _ in range(7):
            cmd = tracker_inv.update(ball_pos=(1100.0, 360.0), frame_w=W, frame_h=H, now=t)
            t += 0.05
        self.assertIsNotNone(cmd)
        assert cmd is not None
        self.assertEqual(cmd.axis, "pan")
        self.assertLess(cmd.d_pan_deg, 0.0)
        self.assertEqual(cmd.d_tilt_deg, 0.0)

    def test_overlay_draws_without_mutating_source(self) -> None:
        tracker = StableBallTracker(_make_cfg())
        tracker.update(ball_pos=(640.0, 360.0), frame_w=W, frame_h=H, now=1.0)
        src = np.zeros((H, W, 3), dtype=np.uint8)
        out = draw_tracker_overlay(src, tracker.snapshot())
        self.assertEqual(out.shape, src.shape)
        self.assertEqual(int(src.sum()), 0)
        self.assertGreater(int(out.sum()), 0)


if __name__ == "__main__":
    unittest.main()
