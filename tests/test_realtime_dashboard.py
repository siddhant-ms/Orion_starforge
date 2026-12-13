from __future__ import annotations

import math
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from backend.realtime_dashboard import create_app
from taurus.vision.hand_gestures import (
    OpenClosePulseDetector,
    classify_open_close_state,
    is_closed_fist,
    is_index_only_pose,
    is_open_hand,
    map_cam_to_canvas,
)
from taurus.vision.yellow_detector import RealtimeYellowBallDetector


@dataclass
class _Pt:
    x: float
    y: float


def _make_hand(*, extended_fingers: set[str]) -> list[_Pt]:
    pts = [_Pt(0.5, 0.8)] * 21  # 0 = wrist
    # MCP joints around palm
    pts[5] = _Pt(0.45, 0.55)
    pts[9] = _Pt(0.50, 0.52)
    pts[13] = _Pt(0.55, 0.54)
    pts[17] = _Pt(0.60, 0.58)
    # Thumb IP (3) and Tip (4)
    pts[3] = _Pt(0.42, 0.62)
    pts[4] = _Pt(0.28, 0.56) if "thumb" in extended_fingers else _Pt(0.48, 0.60)
    # Finger PIP / TIP pairs
    for name, mcp_i, pip_i, tip_i in [
        ("idx", 5, 6, 8),
        ("mid", 9, 10, 12),
        ("ring", 13, 14, 16),
        ("pinky", 17, 18, 20),
    ]:
        mx, my = pts[mcp_i].x, pts[mcp_i].y
        if name in extended_fingers:
            pts[pip_i] = _Pt(mx, my - 0.10)
            pts[tip_i] = _Pt(mx, my - 0.24)
        else:
            pts[pip_i] = _Pt(mx, my - 0.03)
            pts[tip_i] = _Pt(mx, my + 0.04)
    return pts


class RealtimeSystemTests(unittest.TestCase):
    def test_realtime_yellow_detector_rejects_false_positives_and_holds_steady_track(self) -> None:
        det = RealtimeYellowBallDetector(confirm_frames=3)

        # 1. Rejects elongated bars/strips and neutral grey circles
        bg = np.full((480, 640, 3), (30, 32, 36), dtype=np.uint8)
        cv2.rectangle(bg, (60, 60), (220, 110), (0, 240, 245), -1)  # thin yellow bar
        cv2.ellipse(bg, (480, 100), (95, 25), 0, 0, 360, (0, 240, 245), -1)  # elongated ellipse
        cv2.circle(bg, (480, 320), 34, (175, 185, 190), -1)  # muted grey circle (low saturation)
        for i in range(4):
            self.assertEqual(det.detect(bg, timestamp_seconds=1.0 + i * 0.04), [])

        # 2. Genuine vivid yellow sphere requires 3 consecutive frames to confirm (no 1-frame flash!)
        ball_img = np.full((480, 640, 3), (30, 32, 36), dtype=np.uint8)
        cv2.circle(ball_img, (320, 240), 34, (0, 235, 245), -1)
        self.assertEqual(det.detect(ball_img, timestamp_seconds=2.00), [])  # hit 1
        self.assertEqual(det.detect(ball_img, timestamp_seconds=2.04), [])  # hit 2
        confirmed, mask = det.detect(ball_img, timestamp_seconds=2.08, return_mask=True)  # hit 3 -> confirmed!
        self.assertEqual(mask.shape, (480, 640))
        self.assertEqual(len(confirmed), 1)
        ball_id = confirmed[0]["id"]
        self.assertFalse(confirmed[0]["coasting"])

        # 3. Once confirmed, brief 2-frame blink/blur does NOT drop or flicker the ball ID!
        blank = np.full((480, 640, 3), (30, 32, 36), dtype=np.uint8)
        coasting = det.detect(blank, timestamp_seconds=2.12)
        self.assertEqual(len(coasting), 1)
        self.assertEqual(coasting[0]["id"], ball_id)
        self.assertTrue(coasting[0]["coasting"])

        # Reappears next frame with slight shadow notch -> stays same ID without re-confirming!
        notched = ball_img.copy()
        cv2.circle(notched, (348, 252), 9, (30, 32, 36), -1)
        recovered = det.detect(notched, timestamp_seconds=2.16)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]["id"], ball_id)
        self.assertFalse(recovered[0]["coasting"])

    def test_hand_gesture_classifiers_and_open_close_scan_trigger(self) -> None:
        fist = _make_hand(extended_fingers=set())
        self.assertTrue(is_closed_fist(fist))
        self.assertFalse(is_open_hand(fist))
        self.assertEqual(classify_open_close_state(fist), "CLOSE")

        open_hand = _make_hand(extended_fingers={"thumb", "idx", "mid", "ring", "pinky"})
        self.assertFalse(is_closed_fist(open_hand))
        self.assertTrue(is_open_hand(open_hand))
        self.assertEqual(classify_open_close_state(open_hand), "OPEN")

        idx_only = _make_hand(extended_fingers={"idx"})
        self.assertTrue(is_index_only_pose(idx_only))
        self.assertIsNone(classify_open_close_state(idx_only))

        # Test OPEN -> CLOSE -> OPEN -> CLOSE -> OPEN -> CLOSE (3 cycles) pulse trigger
        det = OpenClosePulseDetector(debounce_frames=2, window_sec=5.0, cooldown_sec=2.0)
        t = 1.0
        # Starting from CLOSE does not break subsequent OPEN-CLOSE x3
        for state in ("CLOSE", "CLOSE"):
            res = det.update(state, t)
            self.assertFalse(res["triggered"])
            t += 0.05

        seq = ("OPEN", "CLOSE", "OPEN", "CLOSE", "OPEN", "CLOSE")
        triggered_count = 0
        for idx_step, state in enumerate(seq):
            # Feed 2 debounced frames per state plus a mid-transition None frame
            res1 = det.update(state, t)
            self.assertFalse(res1["triggered"])
            t += 0.05
            res2 = det.update(state, t)
            if idx_step < len(seq) - 1:
                self.assertFalse(res2["triggered"])
                self.assertEqual(res2["steps"], idx_step + 1)
            else:
                self.assertTrue(res2["triggered"])
                triggered_count += 1
            t += 0.05
            det.update(None, t)  # mid-transition frame must not reset sequence
            t += 0.10
        self.assertEqual(triggered_count, 1)

        cx, cy = map_cam_to_canvas(0.5, 0.5, 1280, 720)
        self.assertAlmostEqual(cx, 640.0, delta=1.0)
        self.assertAlmostEqual(cy, 360.0, delta=1.0)

    def test_dashboard_api_routes_and_calibration_controls(self) -> None:
        app = create_app(pi_host="127.0.0.1")
        with TestClient(app) as client:
            r_home = client.get("/")
            self.assertEqual(r_home.status_code, 200)
            self.assertIn("Start Pi", r_home.text)
            self.assertIn("Stop Pi", r_home.text)
            self.assertIn("Start Stream", r_home.text)
            self.assertIn("Stop Stream", r_home.text)
            self.assertIn("Enable Gesture", r_home.text)
            self.assertIn("Stop Gesture", r_home.text)
            self.assertIn("Gesture Control Feed", r_home.text)
            self.assertIn("Pan-Tilt Calibration", r_home.text)
            self.assertIn("Live Feed", r_home.text)
            self.assertIn("3D View", r_home.text)
            self.assertIn("Reset view", r_home.text)
            self.assertIn("/static/vendor/three/three.module.min.js", r_home.text)

            # Verify offline static Three.js & 3D scene assets are served locally
            r_v3d = client.get("/static/view3d.js")
            self.assertEqual(r_v3d.status_code, 200)
            self.assertIn("setBalls", r_v3d.text)
            self.assertEqual(client.get("/static/vendor/three/three.module.min.js").status_code, 200)
            self.assertEqual(client.get("/static/vendor/three/OrbitControls.js").status_code, 200)

            # Verify NO sliders exist anywhere in the dashboard
            self.assertNotIn("Yellow Ball Precision Filter", r_home.text)
            self.assertNotIn('type="range"', r_home.text)

            # Verify Gesture Control Feed sits above Pan-Tilt Calibration & Servos
            self.assertLess(
                r_home.text.index("Gesture Control Feed"),
                r_home.text.index("Pan-Tilt Calibration"),
            )
            # Verify gesture <img> does NOT preload /gesture_feed before gestures are enabled
            self.assertIn('<img id="gesture-img" alt="Live Hand Gesture Webcam Feed" />', r_home.text)

            state = client.get("/api/state").json()
            self.assertFalse(state["stream_active"])
            self.assertFalse(state["gesture_active"])
            self.assertTrue(state["flip_180"])
            self.assertTrue(state["exit_track_enabled"])
            self.assertEqual(state["gimbal"]["pan_limit_deg"], 90.0)
            self.assertEqual(state["gimbal"]["tilt_limit_deg"], 90.0)
            self.assertEqual(state["detector"]["confirm_frames"], 1)
            self.assertEqual(state["ball_diameter_cm"], 6.0)
            self.assertIn("pan_deg", state["tracker"])
            self.assertIn("tilt_deg", state["tracker"])

            # Detector tuning endpoint
            res = client.post(
                "/api/detector/tune",
                json={"h_min": 20, "h_max": 35, "min_solidity": 0.88, "confirm_frames": 4, "show_mask": True, "flip_180": False},
            )
            self.assertEqual(res.status_code, 200)
            st = res.json()["state"]
            self.assertEqual(st["detector"]["h_min"], 20)
            self.assertEqual(st["detector"]["h_max"], 35)
            self.assertEqual(st["detector"]["min_solidity"], 0.88)
            self.assertEqual(st["detector"]["confirm_frames"], 4)
            self.assertTrue(st["show_mask"])
            self.assertFalse(st["flip_180"])

            # Calibration endpoint
            cal = client.post(
                "/api/gimbal/calibrate",
                json={"invert_pan": True, "exit_pan_step_deg": 18, "exit_track_enabled": True},
            )
            self.assertEqual(cal.status_code, 200)
            self.assertTrue(cal.json()["state"]["gimbal"]["invert_pan"])
            self.assertEqual(cal.json()["state"]["gimbal"]["exit_pan_step_deg"], 18.0)

            # Slow 15-degree pan + tilt field scan start/stop routes
            scan_start = client.post("/api/gimbal/scan/start")
            self.assertEqual(scan_start.status_code, 200)
            body = scan_start.json()
            self.assertTrue(body["ok"])
            self.assertTrue(body["scan_running"])
            self.assertEqual(body["pan_stops"], [-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0])
            scan_stop = client.post("/api/gimbal/scan/stop")
            self.assertEqual(scan_stop.status_code, 200)
            self.assertFalse(scan_stop.json()["scan_running"])

            # Stop endpoints idempotent
            self.assertEqual(client.post("/api/stream/stop").status_code, 200)
            self.assertEqual(client.post("/api/gesture/stop").status_code, 200)


if __name__ == "__main__":
    unittest.main()
