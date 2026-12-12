"""Live Pi Cam Yellow Ball Detection + Hand-Gesture Single-Ball Lock + Boundary-Exit Pan-Tilt Control.

What this runs on your PC:
  1. Left pane  (Live Pi Feed): pulls low-latency 1280x720 MJPEG from pihost.local:7123/stream.mjpg
     (latest-frame-wins, drops stale frames) and detects ONLY yellow balls using
     taurus.vision.yellow_detector.YellowBallDetector (each ball is a distinct tracked entity).
  2. Right pane (PC Webcam): runs MediaPipe HandLandmarker (models/hand_landmarker.task):
       - Left hand index finger -> magnetic pointer on the Pi feed to target a ball
       - Right hand closed fist -> locks onto ONE yellow ball entity at a time (open hand unlocks)
  3. Autonomous Boundary-Exit Triggers -> Raspberry Pi GPIO 12 (Pan) & GPIO 13 (Tilt):
       - Whenever the locked ball enters the outer boundary zone or leaves the frame
         (e.g. TOP_RIGHT corner, LEFT edge, BOTTOM_LEFT), computes the exit direction from its
         last position & velocity and immediately sends a UDP pan/tilt trigger to pihost.local:7124
         so the gimbal turns to follow and keep the ball in view!

Keys:
  a = toggle magnetic aim-assist
  f = toggle hands-free auto-lock (automatically locks onto the closest yellow ball)
  c = center pan-tilt servos (0, 0)
  x = invert pan servo direction
  y = invert tilt servo direction
  q = quit

Usage:
  .venv\\Scripts\\python.exe backend\\gesture_ball_tracker.py
  .venv\\Scripts\\python.exe backend\\gesture_ball_tracker.py --pi-host pihost.local --auto-lock
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from taurus.config import provisional_config
from taurus.tracking.boundary_tracker import AsyncPiServoSender, BoundaryPanTiltController
from taurus.vision.yellow_detector import YellowBallDetector

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

# Display pane size (each side-by-side pane)
PANE_W, PANE_H = 640, 360

# Active webcam box mapped onto the Pi feed
CAM_MARGIN_X = 0.12
CAM_MARGIN_Y = 0.12

# Pointer & lock tuning (in Pi frame coordinates; auto-scaled if Pi res differs)
SNAP_MARGIN_RATIO = 0.065
RELEASE_MARGIN_RATIO = 0.14
MIN_ALPHA = 0.22
MAX_ALPHA = 0.72
SPEED_REF_PX = 45.0

# Fist latch hysteresis
FIST_LOCK_FRAMES = 2
FIST_RELEASE_FRAMES = 8

# Sticky lock recovery distance (fraction of frame width)
STICKY_MATCH_RATIO = 0.16


class LatestPiFrameReceiver(threading.Thread):
    """Latest-frame-wins MJPEG reader for pihost.local:7123/stream.mjpg."""

    def __init__(self, host: str, port: int = 7123, path: str = "/stream.mjpg") -> None:
        super().__init__(daemon=True, name="pi-mjpeg-reader")
        self.host = host
        self.port = port
        self.path = path
        self._lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._seq = 0
        self.connected = False
        self.last_error: str | None = None
        self.fps = 0.0
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def get_latest_frame(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            jpeg = self._latest_jpeg
            seq = self._seq
        if jpeg is None:
            return None, seq
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame, seq

    def run(self) -> None:
        fps_count = 0
        fps_t0 = time.monotonic()

        while not self._stop.is_set():
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=4.0)
                conn.connect()
                if conn.sock is not None:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    conn.sock.settimeout(4.0)
                conn.request("GET", self.path, headers={"Connection": "close"})
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} {resp.reason}")

                self.connected = True
                self.last_error = None
                buf = bytearray()

                while not self._stop.is_set():
                    chunk = resp.read(32768)
                    if not chunk:
                        raise ConnectionError("Pi stream closed")
                    buf.extend(chunk)

                    latest_jpeg: bytes | None = None
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi == -1:
                            if len(buf) > 2:
                                del buf[:-2]
                            break
                        if soi > 0:
                            del buf[:soi]
                        eoi = buf.find(b"\xff\xd9", 2)
                        if eoi == -1:
                            if len(buf) > 2_000_000:
                                buf.clear()
                            break
                        latest_jpeg = bytes(buf[: eoi + 2])
                        del buf[: eoi + 2]

                    if latest_jpeg is not None:
                        with self._lock:
                            self._latest_jpeg = latest_jpeg
                            self._seq += 1
                        fps_count += 1
                        now_m = time.monotonic()
                        if now_m - fps_t0 >= 1.0:
                            self.fps = fps_count / (now_m - fps_t0)
                            fps_count = 0
                            fps_t0 = now_m
            except Exception as exc:
                self.connected = False
                self.last_error = str(exc)
                self.fps = 0.0
                time.sleep(0.5)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass


def _dist2d(a: Any, b: Any) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def map_cam_to_world(norm_x: float, norm_y: float, world_w: int, world_h: int) -> tuple[float, float]:
    ux = (norm_x - CAM_MARGIN_X) / max(1e-4, 1.0 - 2.0 * CAM_MARGIN_X)
    uy = (norm_y - CAM_MARGIN_Y) / max(1e-4, 1.0 - 2.0 * CAM_MARGIN_Y)
    ux = max(0.0, min(1.0, ux))
    uy = max(0.0, min(1.0, uy))
    return ux * world_w, uy * world_h


def is_closed_fist(landmarks: list[Any]) -> bool:
    wrist = landmarks[0]
    folded_count = 0
    for tip_idx, mcp_idx in [(8, 5), (12, 9), (16, 13), (20, 17)]:
        tip_to_wrist = _dist2d(landmarks[tip_idx], wrist)
        mcp_to_wrist = _dist2d(landmarks[mcp_idx], wrist)
        if tip_to_wrist <= mcp_to_wrist * 1.32:
            folded_count += 1
    return folded_count >= 3


def _true_anatomical_hand(handedness_entry: Any, is_mirrored: bool = True) -> str | None:
    if not handedness_entry:
        return None
    top = handedness_entry[0]
    raw = getattr(top, "category_name", None) or getattr(top, "display_name", None)
    if not is_mirrored:
        return raw
    if raw == "Left":
        return "Right"
    if raw == "Right":
        return "Left"
    return raw


def assign_hands(
    hand_landmarks_list: list[Any],
    handedness_list: list[Any],
    prev_left_wrist: tuple[float, float] | None,
    cam_w: int,
    cam_h: int,
) -> tuple[list[Any] | None, list[Any] | None]:
    cands = []
    for idx, lms in enumerate(hand_landmarks_list[:2]):
        h_entry = handedness_list[idx] if idx < len(handedness_list) else None
        true_side = _true_anatomical_hand(h_entry, is_mirrored=True)
        wrist_px = (lms[0].x * cam_w, lms[0].y * cam_h)
        cands.append({"lms": lms, "side": true_side, "wrist": wrist_px})

    if not cands:
        return None, None

    if len(cands) == 1:
        c = cands[0]
        if c["side"] == "Left":
            return c["lms"], None
        if c["side"] == "Right":
            if prev_left_wrist is not None:
                d = math.hypot(c["wrist"][0] - prev_left_wrist[0], c["wrist"][1] - prev_left_wrist[1])
                if d < 95.0:
                    return c["lms"], None
            return None, c["lms"]
        return c["lms"], None

    left_c = next((c for c in cands if c["side"] == "Left"), None)
    right_c = next((c for c in cands if c["side"] == "Right"), None)
    if left_c and right_c:
        return left_c["lms"], right_c["lms"]

    if prev_left_wrist is not None:
        cands.sort(key=lambda c: math.hypot(c["wrist"][0] - prev_left_wrist[0], c["wrist"][1] - prev_left_wrist[1]))
        return cands[0]["lms"], cands[1]["lms"]

    cands.sort(key=lambda c: c["wrist"][0])
    return cands[0]["lms"], cands[1]["lms"]


def find_ball_under_cursor(
    entities: list[dict[str, Any]],
    cx: float,
    cy: float,
    current_hover_id: str | None,
    aim_assist_on: bool,
    frame_w: int,
) -> dict[str, Any] | None:
    snap_margin = frame_w * SNAP_MARGIN_RATIO
    release_margin = frame_w * RELEASE_MARGIN_RATIO
    best_ball = None
    best_score = float("inf")

    for ball in entities:
        dist = math.hypot(ball["x"] - cx, ball["y"] - cy)
        is_cur = ball["id"] == current_hover_id
        if aim_assist_on:
            limit = ball["r"] + (release_margin if is_cur else snap_margin)
            bonus = 24.0 if is_cur else 0.0
        else:
            limit = ball["r"] + 16.0
            bonus = 0.0

        if dist <= limit:
            score = dist - bonus
            if score < best_score:
                best_score = score
                best_ball = ball
    return best_ball


def resolve_locked_ball(
    entities: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    locked_id: str | None,
    last_known_pos: tuple[float, float] | None,
    frame_w: int,
) -> dict[str, Any] | None:
    if locked_id is None or not entities:
        return None
    if locked_id in by_id:
        return by_id[locked_id]
    if last_known_pos is None:
        return None

    lx, ly = last_known_pos
    max_dist = frame_w * STICKY_MATCH_RATIO
    best = None
    best_dist = max_dist
    for det in entities:
        d = math.hypot(det["x"] - lx, det["y"] - ly)
        if d < best_dist:
            best_dist = d
            best = det
    return best


def emit_event(event_name: str, target_id: str | None = None, pos: Any = None, extra: dict | None = None) -> None:
    payload = {
        "event": event_name,
        "target_id": target_id,
        "position": pos,
        "extra": extra or {},
        "timestamp": round(time.time(), 3),
    }
    print("TRIGGER ->", json.dumps(payload), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Taurus Live Pi Feed + Hand Gesture Single-Ball Lock + Boundary-Exit Pan-Tilt Triggers"
    )
    parser.add_argument("--pi-host", default=os.getenv("TAURUS_PI_HOST", "pihost.local"))
    parser.add_argument("--pi-stream-port", type=int, default=7123)
    parser.add_argument("--pi-servo-port", type=int, default=7124)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to hand_landmarker.task")
    parser.add_argument("--webcam-index", type=int, default=0, help="PC webcam index for hand gestures")
    parser.add_argument("--no-gesture", action="store_true", help="Disable PC webcam gestures and run auto-lock")
    parser.add_argument("--auto-lock", action="store_true", help="Automatically lock onto closest yellow ball")
    parser.add_argument("--invert-pan", action="store_true", help="Flip pan servo direction")
    parser.add_argument("--invert-tilt", action="store_true", help="Flip tilt servo direction")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = provisional_config()
    cfg.invert_pan = args.invert_pan
    cfg.invert_tilt = args.invert_tilt

    detector = YellowBallDetector(cfg.yellow_detector)
    pi_rx = LatestPiFrameReceiver(args.pi_host, args.pi_stream_port)
    pi_rx.start()

    servo_sender = AsyncPiServoSender(args.pi_host, args.pi_servo_port, enabled=True)
    ping_ack = servo_sender.send_sync({"type": "ping", "t": time.time()})
    if ping_ack and ping_ack.get("ok"):
        print(
            f"[Pi Servo Connected] backend={ping_ack.get('backend')} "
            f"pan_pin=GPIO{ping_ack.get('pan_pin')} tilt_pin=GPIO{ping_ack.get('tilt_pin')}",
            flush=True,
        )
    else:
        print(f"[Pi Servo] No initial UDP ack from {args.pi_host}:{args.pi_servo_port} (will keep sending)", flush=True)

    boundary_ctrl = BoundaryPanTiltController(config=cfg, sender=servo_sender)

    # Optional PC webcam + MediaPipe HandLandmarker for gesture lock
    gesture_enabled = not args.no_gesture
    cam: cv2.VideoCapture | None = None
    landmarker = None
    if gesture_enabled:
        model_path = Path(args.model)
        if not model_path.exists():
            print(f"[Gesture] Missing {model_path} — falling back to hands-free auto-lock", flush=True)
            gesture_enabled = False
        else:
            cam = cv2.VideoCapture(args.webcam_index)
            if not cam.isOpened():
                print(f"[Gesture] Could not open webcam #{args.webcam_index} — falling back to hands-free auto-lock", flush=True)
                gesture_enabled = False
                cam = None
            else:
                base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
                options = vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.60,
                    min_hand_presence_confidence=0.55,
                    min_tracking_confidence=0.55,
                )
                landmarker = vision.HandLandmarker.create_from_options(options)

    auto_lock_mode = args.auto_lock or (not gesture_enabled)
    aim_assist_on = True

    fist_closed_streak = 0
    fist_open_streak = 0
    right_fist_latched = False

    cursor_pt: list[float] | None = None
    snap_pt: list[float] | None = None
    prev_left_wrist: tuple[float, float] | None = None

    hover_id: str | None = None
    locked_id: str | None = None
    last_known_pos: tuple[float, float] | None = None
    last_ts_ms = 0
    last_banner = "Ready — point Left Hand & close Right Fist to lock a yellow ball"
    last_banner_until = 0.0

    print("[Taurus] Running live Pi tracker. Press 'q' to quit, 'c' to center, 'x'/'y' to invert pan/tilt, 'f' for auto-lock.", flush=True)

    try:
        while True:
            now_mono = time.monotonic()
            now_wall = time.time()

            # 1. Grab latest live Pi frame
            world_raw, _ = pi_rx.get_latest_frame()
            if world_raw is None:
                world_frame = np.full((720, 1280, 3), (18, 22, 28), dtype=np.uint8)
                cv2.putText(
                    world_frame,
                    f"Connecting to Pi feed {args.pi_host}:{args.pi_stream_port}/stream.mjpg ...",
                    (80, 360),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (180, 200, 220),
                    2,
                    cv2.LINE_AA,
                )
                entities: list[dict[str, Any]] = []
            else:
                world_frame = world_raw
                dets = detector.detect(world_frame, timestamp_seconds=now_wall)
                entities = []
                for det in dets:
                    vx, vy = detector.get_track_velocity(det.id)
                    entities.append(
                        {
                            "id": det.entity_id,
                            "num_id": det.id,
                            "x": det.center_x,
                            "y": det.center_y,
                            "r": det.radius,
                            "vx": vx,
                            "vy": vy,
                        }
                    )

            world_h, world_w = world_frame.shape[:2]
            by_id = {e["id"]: e for e in entities}

            # 2. Grab PC webcam frame for MediaPipe gesture lock
            pointer_active = False
            left_lms = None
            right_lms = None
            if gesture_enabled and cam is not None and landmarker is not None:
                ok_cam, cam_frame = cam.read()
                if ok_cam:
                    cam_frame = cv2.flip(cam_frame, 1)
                    cam_frame = cv2.resize(cam_frame, (PANE_W, PANE_H))

                    bx1, by1 = int(CAM_MARGIN_X * PANE_W), int(CAM_MARGIN_Y * PANE_H)
                    bx2, by2 = int((1.0 - CAM_MARGIN_X) * PANE_W), int((1.0 - CAM_MARGIN_Y) * PANE_H)
                    cv2.rectangle(cam_frame, (bx1, by1), (bx2, by2), (70, 75, 90), 1)

                    rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    ts_ms = int(now_mono * 1000)
                    if ts_ms <= last_ts_ms:
                        ts_ms = last_ts_ms + 1
                    last_ts_ms = ts_ms

                    res = landmarker.detect_for_video(mp_img, ts_ms)
                    left_lms, right_lms = assign_hands(
                        res.hand_landmarks, res.handedness, prev_left_wrist, PANE_W, PANE_H
                    )

                    if right_lms is not None and is_closed_fist(right_lms):
                        fist_closed_streak += 1
                        fist_open_streak = 0
                        if fist_closed_streak >= FIST_LOCK_FRAMES:
                            right_fist_latched = True
                    else:
                        if right_lms is not None:
                            fist_open_streak += 1
                        fist_closed_streak = 0
                        if fist_open_streak >= FIST_RELEASE_FRAMES:
                            right_fist_latched = False

                    if left_lms is not None:
                        pointer_active = True
                        prev_left_wrist = (left_lms[0].x * PANE_W, left_lms[0].y * PANE_H)
                        raw_x, raw_y = map_cam_to_world(left_lms[8].x, left_lms[8].y, world_w, world_h)
                        if cursor_pt is None:
                            cursor_pt = [raw_x, raw_y]
                        else:
                            jump = math.hypot(raw_x - cursor_pt[0], raw_y - cursor_pt[1])
                            speed_ratio = min(1.0, jump / SPEED_REF_PX)
                            alpha = MIN_ALPHA + (MAX_ALPHA - MIN_ALPHA) * speed_ratio
                            cursor_pt[0] += (raw_x - cursor_pt[0]) * alpha
                            cursor_pt[1] += (raw_y - cursor_pt[1]) * alpha

                        tip_x, tip_y = int(left_lms[8].x * PANE_W), int(left_lms[8].y * PANE_H)
                        cv2.circle(cam_frame, (tip_x, tip_y), 8, (0, 255, 255), -1)
                        cv2.circle(cam_frame, (tip_x, tip_y), 13, (0, 255, 0), 2)
                        cv2.putText(
                            cam_frame,
                            "LEFT-POINTER",
                            (min(PANE_W - 130, tip_x + 14), tip_y + 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 255),
                            2,
                        )
                    else:
                        cursor_pt = None
                        snap_pt = None
                        prev_left_wrist = None
                        hover_id = None

                    if right_lms is not None:
                        rw_x, rw_y = int(right_lms[0].x * PANE_W), int(right_lms[0].y * PANE_H)
                        r_tag = "RIGHT-FIST: LOCKED" if right_fist_latched else "RIGHT-HAND: OPEN"
                        r_col = (0, 165, 255) if right_fist_latched else (180, 180, 180)
                        cv2.circle(cam_frame, (rw_x, rw_y), 10, r_col, -1)
                        cv2.putText(
                            cam_frame,
                            r_tag,
                            (max(10, min(PANE_W - 185, rw_x - 60)), max(48, rw_y - 14)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            r_col,
                            2,
                        )
                else:
                    cam_frame = np.full((PANE_H, PANE_W, 3), (18, 22, 28), dtype=np.uint8)
            else:
                cam_frame = np.full((PANE_H, PANE_W, 3), (16, 20, 26), dtype=np.uint8)
                cv2.putText(
                    cam_frame,
                    "AUTO-LOCK MODE (No Gesture Cam)",
                    (90, PANE_H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (160, 190, 220),
                    2,
                )

            # 3. Single-Ball Entity Locking Logic (strictly ONE locked ball at a time)
            hovered_ball = None
            if not auto_lock_mode:
                if locked_id is None and pointer_active and cursor_pt is not None:
                    hovered_ball = find_ball_under_cursor(
                        entities, cursor_pt[0], cursor_pt[1], hover_id, aim_assist_on, world_w
                    )
                    hover_id = hovered_ball["id"] if hovered_ball is not None else None

                if locked_id is None:
                    if right_fist_latched and hovered_ball is not None:
                        locked_id = hovered_ball["id"]
                        last_known_pos = (hovered_ball["x"], hovered_ball["y"])
                        boundary_ctrl.reset()
                        emit_event(
                            "ball_locked",
                            locked_id,
                            pos=[round(hovered_ball["x"], 1), round(hovered_ball["y"], 1)],
                            extra={"mode": "gesture_fist_lock"},
                        )
                else:
                    if not right_fist_latched:
                        prev_id = locked_id
                        locked_id = None
                        last_known_pos = None
                        boundary_ctrl.reset()
                        emit_event("ball_unlocked", prev_id, extra={"reason": "right_fist_opened"})
            else:
                # Hands-free auto-lock mode: lock onto ONE ball (largest/closest) if none locked
                if locked_id is None and entities:
                    locked_id = entities[0]["id"]
                    last_known_pos = (entities[0]["x"], entities[0]["y"])
                    boundary_ctrl.reset()
                    emit_event("ball_locked", locked_id, extra={"mode": "auto_lock"})

            locked_ball = (
                resolve_locked_ball(entities, by_id, locked_id, last_known_pos, world_w)
                if locked_id is not None
                else None
            )

            if locked_ball is not None:
                locked_id = locked_ball["id"]
                last_known_pos = (locked_ball["x"], locked_ball["y"])
                ball_pos: tuple[float, float] | None = (locked_ball["x"], locked_ball["y"])
                ball_vel = (locked_ball["vx"], locked_ball["vy"])
            else:
                ball_pos = None
                ball_vel = (0.0, 0.0)

            # 4. Autonomous Boundary-Zone & Frame-Exit Pan-Tilt Triggers -> Raspberry Pi
            decision = boundary_ctrl.update(
                locked_id=locked_id,
                ball_pos=ball_pos,
                ball_vel=ball_vel,
                frame_w=world_w,
                frame_h=world_h,
                now=now_mono,
            )
            if decision is not None:
                emit_event(
                    decision.event,
                    target_id=decision.target_id,
                    pos=list(decision.last_pos) if decision.last_pos else None,
                    extra={
                        "zone": decision.zone,
                        "d_pan_deg": decision.d_pan_deg,
                        "d_tilt_deg": decision.d_tilt_deg,
                        "step": decision.step_index,
                    },
                )
                last_banner = (
                    f"{decision.event.upper()} [{decision.zone}] "
                    f"pan {decision.d_pan_deg:+.1f}deg tilt {decision.d_tilt_deg:+.1f}deg"
                )
                last_banner_until = now_mono + 1.5

            # 5. Draw Boundary Safe-Box, Entities, Lock Reticle & HUD on Live Pi View
            mx1 = int(world_w * cfg.boundary_margin_x)
            my1 = int(world_h * cfg.boundary_margin_y)
            mx2 = int(world_w * (1.0 - cfg.boundary_margin_x))
            my2 = int(world_h * (1.0 - cfg.boundary_margin_y))
            box_color = (0, 140, 255) if (decision is not None) else (75, 110, 145)
            cv2.rectangle(world_frame, (mx1, my1), (mx2, my2), box_color, 2)
            cv2.putText(
                world_frame,
                "SAFE BOUNDARY (EXIT -> SERVO TRIGGER)",
                (mx1 + 8, my1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                1,
                cv2.LINE_AA,
            )

            if pointer_active and cursor_pt is not None and not auto_lock_mode:
                if locked_ball is not None:
                    tx, ty = float(locked_ball["x"]), float(locked_ball["y"])
                    p_col = (0, 255, 0)
                elif hovered_ball is not None and aim_assist_on:
                    tx, ty = float(hovered_ball["x"]), float(hovered_ball["y"])
                    p_col = (0, 255, 255)
                else:
                    tx, ty = cursor_pt[0], cursor_pt[1]
                    p_col = (255, 255, 0)

                if snap_pt is None:
                    snap_pt = [tx, ty]
                else:
                    snap_pt[0] += (tx - snap_pt[0]) * 0.42
                    snap_pt[1] += (ty - snap_pt[1]) * 0.42

                sx, sy = int(snap_pt[0]), int(snap_pt[1])
                cv2.circle(world_frame, (sx, sy), 18, p_col, 2, cv2.LINE_AA)
                cv2.circle(world_frame, (sx, sy), 5, p_col, -1, cv2.LINE_AA)
                cv2.line(world_frame, (sx - 28, sy), (sx - 10, sy), p_col, 2, cv2.LINE_AA)
                cv2.line(world_frame, (sx + 10, sy), (sx + 28, sy), p_col, 2, cv2.LINE_AA)
                cv2.line(world_frame, (sx, sy - 28), (sx, sy - 10), p_col, 2, cv2.LINE_AA)
                cv2.line(world_frame, (sx, sy + 10), (sx, sy + 28), p_col, 2, cv2.LINE_AA)

            snap_margin_px = int(world_w * SNAP_MARGIN_RATIO)
            for ent in entities:
                cx, cy, r = int(ent["x"]), int(ent["y"]), int(ent["r"])
                is_locked = locked_ball is not None and ent["id"] == locked_ball["id"]
                is_hovered = (
                    not is_locked
                    and locked_id is None
                    and hovered_ball is not None
                    and ent["id"] == hovered_ball["id"]
                )

                if is_locked:
                    color, thick, tag = (0, 255, 0), 4, f"LOCKED: {ent['id']} ({cx},{cy})"
                elif is_hovered:
                    color, thick, tag = (0, 255, 255), 3, f"TARGET: {ent['id']} (CLOSE R-FIST)"
                else:
                    color, thick, tag = (200, 200, 200), 2, ent["id"]

                if aim_assist_on and locked_id is None and pointer_active and not auto_lock_mode:
                    cv2.circle(world_frame, (cx, cy), r + snap_margin_px, (95, 95, 130), 1)
                cv2.circle(world_frame, (cx, cy), r + 6, color, thick, cv2.LINE_AA)
                cv2.putText(
                    world_frame,
                    tag,
                    (max(10, cx - 90), max(30, cy - r - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            # Top status bar on Pi feed
            ack = servo_sender.last_ack or {}
            pan_disp = ack.get("target_pan_deg", ack.get("pan_deg", 0.0))
            tilt_disp = ack.get("target_tilt_deg", ack.get("tilt_deg", 0.0))
            mode_str = "AUTO-LOCK" if auto_lock_mode else ("GESTURE + AIM" if aim_assist_on else "GESTURE")
            pi_hdr = (
                f"PI LIVE {pi_rx.fps:.1f}fps | {mode_str} | "
                f"SERVO pan={pan_disp:+.1f} tilt={tilt_disp:+.1f} ({ack.get('backend', '?')})"
            )
            cv2.rectangle(world_frame, (0, 0), (world_w, 44), (12, 16, 22), -1)
            cv2.putText(world_frame, pi_hdr, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 240, 140), 2, cv2.LINE_AA)

            if now_mono < last_banner_until:
                cv2.rectangle(world_frame, (0, world_h - 46), (world_w, world_h), (25, 45, 70), -1)
                cv2.putText(
                    world_frame,
                    last_banner,
                    (16, world_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 230, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Resize Pi pane to match gesture pane side-by-side cleanly
            left_pane = cv2.resize(world_frame, (PANE_W, PANE_H))
            status_msg = (
                f"LOCKED {locked_id} | OPEN R-HAND TO UNLOCK"
                if (locked_id is not None and not auto_lock_mode)
                else ("AUTO-LOCK ACTIVE (press 'f' for gesture)" if auto_lock_mode else "L-HAND: POINT | R-FIST: LOCK ONE BALL")
            )
            cv2.rectangle(cam_frame, (0, 0), (PANE_W, 34), (12, 16, 22), -1)
            cv2.putText(cam_frame, status_msg, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

            combined = np.hstack([left_pane, cam_frame])
            cv2.imshow("Taurus — Live Pi Yellow Ball Tracker + Gesture Lock + Pan/Tilt", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("a"):
                aim_assist_on = not aim_assist_on
            elif key == ord("f"):
                auto_lock_mode = not auto_lock_mode
                locked_id = None
                last_known_pos = None
                boundary_ctrl.reset()
            elif key == ord("c"):
                servo_sender.send_async({"type": "center", "t": time.time()})
                last_banner = "CENTERING SERVOS -> (0.0, 0.0)"
                last_banner_until = now_mono + 1.2
            elif key == ord("x"):
                boundary_ctrl.invert_pan = not boundary_ctrl.invert_pan
                last_banner = f"INVERT PAN = {boundary_ctrl.invert_pan}"
                last_banner_until = now_mono + 1.2
            elif key == ord("y"):
                boundary_ctrl.invert_tilt = not boundary_ctrl.invert_tilt
                last_banner = f"INVERT TILT = {boundary_ctrl.invert_tilt}"
                last_banner_until = now_mono + 1.2
    finally:
        pi_rx.stop()
        servo_sender.close()
        if landmarker is not None:
            landmarker.close()
        if cam is not None:
            cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
