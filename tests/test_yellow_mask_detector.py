from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.yellow_mask_tracker import YellowMaskDetector, estimate_ball_3d, isolate_yellow_frame
from taurus.tracking.stable_tracker import StableBallTracker, load_stable_tracker_config


class YellowMaskDetectorTests(unittest.TestCase):
    def test_isolates_only_neon_yellow_spheres_and_blacks_out_non_sphere_blobs(self) -> None:
        det = YellowMaskDetector()
        frame = np.full((448, 800, 3), (120, 90, 80), dtype=np.uint8)  # non-yellow background
        cv2.circle(frame, (650, 224), 42, (20, 245, 225), -1)         # neon optic-yellow ball
        cv2.circle(frame, (180, 224), 42, (230, 80, 30), -1)          # blue ball
        cv2.rectangle(frame, (260, 60), (460, 115), (0, 250, 255), -1)  # non-spherical yellow bar/blob
        poly = np.array([[280, 280], [420, 270], [460, 340], [340, 315], [270, 380]], dtype=np.int32)
        cv2.fillPoly(frame, [poly], (0, 250, 255))                    # jagged irregular yellow blob

        objs, isolated, mask = det.detect_and_isolate(frame, timestamp_seconds=1.0)
        # Only the spherical neon yellow ball is detected
        self.assertEqual(len(objs), 1)
        self.assertAlmostEqual(objs[0]["x"], 650.0, delta=3.0)
        # Background, blue ball, AND non-spherical yellow blobs MUST be pure black (0, 0, 0)
        self.assertEqual(tuple(isolated[20, 20]), (0, 0, 0))
        self.assertEqual(tuple(isolated[224, 180]), (0, 0, 0))
        self.assertEqual(tuple(isolated[85, 360]), (0, 0, 0))   # yellow bar blacked out!
        self.assertEqual(tuple(isolated[300, 350]), (0, 0, 0))  # irregular blob blacked out!
        # Neon yellow ball pixels MUST remain brightly highlighted
        self.assertEqual(tuple(isolated[224, 650]), (20, 245, 225))
        self.assertEqual(int(mask[224, 650]), 255)

    def test_yellow_mask_drives_pan_only_servo_without_tilt(self) -> None:
        det = YellowMaskDetector()
        cfg = load_stable_tracker_config()
        cfg.invert_pan = False
        cfg.step_interval_s = 0.01
        tracker = StableBallTracker(config=cfg)

        frame = np.full((448, 800, 3), (40, 42, 46), dtype=np.uint8)
        # Yellow object in top-right (should pan RIGHT, tilt MUST remain 0)
        cv2.circle(frame, (680, 70), 40, (0, 235, 250), -1)

        cmd = None
        for i in range(6):
            objs, _, _ = det.detect_and_isolate(frame, timestamp_seconds=1.0 + i * 0.03)
            self.assertEqual(len(objs), 1)
            c = tracker.update(balls=objs, frame_w=800, frame_h=448, now=1.0 + i * 0.03)
            if c is not None:
                cmd = c

        self.assertIsNotNone(cmd)
        assert cmd is not None
        self.assertEqual(cmd.axis, "pan")
        self.assertGreater(cmd.d_pan_deg, 0.0)
        self.assertEqual(cmd.d_tilt_deg, 0.0)

    def test_ultra_low_latency_processing_speed(self) -> None:
        det = YellowMaskDetector()
        frame = np.full((448, 800, 3), (40, 42, 46), dtype=np.uint8)
        cv2.circle(frame, (400, 224), 40, (0, 235, 250), -1)
        det.detect_and_isolate(frame, timestamp_seconds=0.1)  # warmup
        t0 = time.perf_counter()
        for i in range(30):
            det.detect_and_isolate(frame, timestamp_seconds=1.0 + i * 0.03)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
        self.assertLess(avg_ms, 10.0)

    def test_estimate_ball_3d_6cm_monocular_depth_and_pan_rotation(self) -> None:
        # At 1280x720 with 102 deg horizontal FOV, fx = 640 / tan(51 deg) ~= 518.26 px.
        # For a 6 cm (0.06 m) ball at depth 0.50 m, radius = (518.26 * 0.06) / (2 * 0.50) ~= 31.10 px.
        p_near = estimate_ball_3d(640.0, 360.0, 31.10, 1280, 720, ball_diameter_m=0.06, fov_h_deg=102.0)
        self.assertAlmostEqual(p_near["depth_m"], 0.50, delta=0.02)
        self.assertAlmostEqual(p_near["x_m"], 0.0, delta=0.01)
        self.assertAlmostEqual(p_near["y_m"], 0.0, delta=0.01)
        self.assertAlmostEqual(p_near["z_m"], -0.50, delta=0.02)

        # Halving apparent radius doubles the estimated depth to ~1.00 m
        p_far = estimate_ball_3d(640.0, 360.0, 15.55, 1280, 720, ball_diameter_m=0.06, fov_h_deg=102.0)
        self.assertAlmostEqual(p_far["depth_m"], 1.00, delta=0.03)
        self.assertAlmostEqual(p_far["z_m"], -1.00, delta=0.03)

        # Panning camera +30 deg to the right puts a centered ball in the +X world quadrant
        p_panned = estimate_ball_3d(
            640.0, 360.0, 15.55, 1280, 720,
            ball_diameter_m=0.06, fov_h_deg=102.0, pan_deg=30.0, tilt_deg=0.0,
        )
        self.assertAlmostEqual(p_panned["x_m"], 0.50, delta=0.03)
        self.assertAlmostEqual(p_panned["z_m"], -0.866, delta=0.03)


if __name__ == "__main__":
    unittest.main()
