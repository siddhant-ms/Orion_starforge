from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.yolo_hsv_detector import (
    DEFAULT_YOLO_MODEL,
    HybridYoloHsvConfig,
    HybridYoloHsvDetector,
    _hsv_refine_in_roi,
    verify_yellow_inside_box,
)


class HybridYoloHsvDetectorTests(unittest.TestCase):
    def test_yellow_color_verification_accepts_yellow_and_rejects_other_balls(self) -> None:
        cfg = HybridYoloHsvConfig()
        # Bright yellow ball -> high yellow ratio
        y_img = np.full((240, 320, 3), (30, 32, 36), dtype=np.uint8)
        cv2.circle(y_img, (160, 120), 40, (0, 235, 245), -1)
        cv2.circle(y_img, (148, 108), 12, (250, 250, 250), -1)  # white glare dot
        ratio, bbox = verify_yellow_inside_box(y_img, 120, 80, 200, 160, cfg.hsv_lower, cfg.hsv_upper)
        self.assertGreater(ratio, 0.70)
        self.assertEqual(bbox, [120, 80, 80, 80])

        # Blue & red sports balls -> rejected (< 0.18)
        for bgr in ((240, 90, 20), (30, 30, 235), (220, 220, 220)):
            other = np.full((240, 320, 3), (30, 32, 36), dtype=np.uint8)
            cv2.circle(other, (160, 120), 40, bgr, -1)
            r_other, _ = verify_yellow_inside_box(other, 120, 80, 200, 160, cfg.hsv_lower, cfg.hsv_upper)
            self.assertLess(r_other, cfg.min_yellow_ratio)

    def test_hsv_roi_bridge_tracks_moving_ball_between_yolo_frames(self) -> None:
        cfg = HybridYoloHsvConfig()
        frame = np.full((360, 640, 3), (30, 32, 36), dtype=np.uint8)
        # Ball moved +22px right from previous YOLO box (300, 180)
        cv2.circle(frame, (322, 180), 34, (0, 235, 245), -1)
        prev_track = {"x": 300.0, "y": 180.0, "r": 34.0, "bbox": [266, 146, 68, 68]}
        refined = _hsv_refine_in_roi(frame, prev_track, cfg.hsv_lower, cfg.hsv_upper)
        self.assertIsNotNone(refined)
        assert refined is not None
        self.assertAlmostEqual(refined["x"], 322.0, delta=3.0)
        self.assertAlmostEqual(refined["y"], 180.0, delta=3.0)

    def test_yolo26n_loads_and_rejects_empty_and_yellow_wall_clutter(self) -> None:
        self.assertTrue(DEFAULT_YOLO_MODEL.exists(), f"Missing {DEFAULT_YOLO_MODEL}")
        det = HybridYoloHsvDetector(HybridYoloHsvConfig(async_inference=False))
        try:
            self.assertTrue(det.yolo_ready)
            # Empty frame -> 0 detections
            blank = np.full((480, 640, 3), (30, 32, 36), dtype=np.uint8)
            self.assertEqual(det.detect(blank, timestamp_seconds=1.0), [])

            # Solid yellow wall + yellow rectangle -> YOLO class 32 rejects non-ball yellow clutter!
            clutter = np.full((480, 640, 3), (30, 32, 36), dtype=np.uint8)
            cv2.rectangle(clutter, (80, 80), (420, 220), (0, 240, 250), -1)
            self.assertEqual(det.detect(clutter, timestamp_seconds=1.1), [])
        finally:
            det.close()

    def test_async_worker_is_non_blocking_for_live_video(self) -> None:
        det = HybridYoloHsvDetector(HybridYoloHsvConfig(async_inference=True))
        try:
            frame = np.full((720, 1280, 3), (30, 32, 36), dtype=np.uint8)
            t0 = time.perf_counter()
            for i in range(10):
                res, mask = det.detect(frame, timestamp_seconds=2.0 + i * 0.03, return_mask=True)
                self.assertEqual(mask.shape, (720, 1280))
                self.assertIsInstance(res, list)
            avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
            # Main live-video thread must stay super fast (<25 ms/frame on 720p)
            self.assertLess(avg_ms, 25.0)
        finally:
            det.close()


if __name__ == "__main__":
    unittest.main()
