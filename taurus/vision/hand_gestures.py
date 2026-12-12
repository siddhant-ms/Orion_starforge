"""Real-time dual-hand MediaPipe gesture recognition for Taurus ball targeting & lock.

Faithfully implements the proven dual-hand pointer + right-fist lock + circular swipe logic:
  - Left hand index finger  -> smooth magnetic pointer across the live Pi feed
  - Left hand index-only    -> circular motion detector (TURN_CLOCKWISE / TURN_ANTICLOCKWISE)
  - Right hand closed fist  -> latches onto the hovered yellow ball (open right hand unlocks)

Key reliability fixes over earlier versions:
  - Keeps webcam frames in native 4:3 (640x480) instead of squashing to 16:9 (which distorted
    MediaPipe landmarks and finger-distance ratios).
  - Uses standard 0.5 detection/presence/tracking thresholds for reliable indoor tracking.
  - Draws full hand skeleton + fingertips + pointer & fist badges directly on the webcam pane.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

CAM_W, CAM_H = 640, 480

# Active camera box mapped onto the full target canvas
CAM_MARGIN_X = 0.12
CAM_MARGIN_Y = 0.12

# Pointer & magnetic aim-assist tuning (in 640px reference pixels; auto-scaled to frame width)
SNAP_MARGIN = 40.0
RELEASE_MARGIN = 100.0
MIN_ALPHA = 0.22
MAX_ALPHA = 0.72
SPEED_REF_PX = 30.0

# Fist latch hysteresis
FIST_LOCK_FRAMES = 2
FIST_RELEASE_FRAMES = 8

# Sticky lock recovery distance (at 640px width; auto-scaled)
STICKY_MATCH_DIST_PX = 115.0

# Circular turn detection
CIRCLE_MIN_POINTS = 10
CIRCLE_MIN_SPAN = 0.085
CIRCLE_MIN_ANGLE = 3.5
CIRCLE_MAX_AGE_SEC = 1.4
CIRCLE_COOLDOWN_SEC = 1.0

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def _dist2d(a: Any, b: Any) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def map_cam_to_canvas(norm_x: float, norm_y: float, target_w: int, target_h: int) -> tuple[float, float]:
    ux = (norm_x - CAM_MARGIN_X) / max(1e-4, 1.0 - 2.0 * CAM_MARGIN_X)
    uy = (norm_y - CAM_MARGIN_Y) / max(1e-4, 1.0 - 2.0 * CAM_MARGIN_Y)
    ux = max(0.0, min(1.0, ux))
    uy = max(0.0, min(1.0, uy))
    return ux * target_w, uy * target_h


def get_finger_states(landmarks: list[Any]) -> tuple[int, dict[str, int]]:
    wrist = landmarks[0]
    palm_scale = max(_dist2d(wrist, landmarks[9]), 1e-4)

    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    four_extended: list[bool] = []
    for t_idx, p_idx in zip(tips, pips):
        tip_d = _dist2d(landmarks[t_idx], wrist)
        pip_d = _dist2d(landmarks[p_idx], wrist)
        four_extended.append(((tip_d - pip_d) > (0.12 * palm_scale)) and (tip_d > pip_d * 1.04))

    thumb_pinky_ratio = _dist2d(landmarks[4], landmarks[17]) / max(_dist2d(landmarks[3], landmarks[17]), 1e-4)
    thumb_index_spread = _dist2d(landmarks[4], landmarks[5]) / palm_scale
    thumb_extended = (thumb_pinky_ratio > 1.06) and (thumb_index_spread > 0.42)

    flags = {
        "thumb": int(thumb_extended),
        "idx": int(four_extended[0]),
        "mid": int(four_extended[1]),
        "ring": int(four_extended[2]),
        "pinky": int(four_extended[3]),
    }
    count = int(thumb_extended) + sum(four_extended)
    return count, flags


def is_closed_fist(landmarks: list[Any]) -> bool:
    wrist = landmarks[0]
    folded_count = 0
    for tip_idx, mcp_idx in [(8, 5), (12, 9), (16, 13), (20, 17)]:
        tip_to_wrist = _dist2d(landmarks[tip_idx], wrist)
        mcp_to_wrist = _dist2d(landmarks[mcp_idx], wrist)
        if tip_to_wrist <= mcp_to_wrist * 1.32:
            folded_count += 1
    return folded_count >= 3


def is_index_only_pose(landmarks: list[Any]) -> bool:
    _, flags = get_finger_states(landmarks)
    return (
        flags["idx"] == 1
        and flags["mid"] == 0
        and flags["ring"] == 0
        and flags["pinky"] == 0
    )


def detect_circle_direction(timed_points: deque | list[tuple[float, float, float]]) -> tuple[str | None, float]:
    pts = list(timed_points)
    if len(pts) < CIRCLE_MIN_POINTS:
        return None, 0.0

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if (max(xs) - min(xs)) < CIRCLE_MIN_SPAN or (max(ys) - min(ys)) < CIRCLE_MIN_SPAN:
        return None, 0.0

    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)

    angles = [math.atan2(y - cy, x - cx) for x, y, _ in pts]
    signed_sweep = 0.0
    for i in range(1, len(angles)):
        delta = angles[i] - angles[i - 1]
        while delta > math.pi:
            delta -= 2.0 * math.pi
        while delta < -math.pi:
            delta += 2.0 * math.pi
        signed_sweep += delta

    if abs(signed_sweep) < CIRCLE_MIN_ANGLE:
        return None, signed_sweep

    if signed_sweep > 0:
        return "TURN_CLOCKWISE", signed_sweep
    return "TURN_ANTICLOCKWISE", signed_sweep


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
    cam_w: int = CAM_W,
    cam_h: int = CAM_H,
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
    detections: list[dict[str, Any]],
    cx: float,
    cy: float,
    current_hover_id: str | None,
    aim_assist_on: bool,
    frame_w: int = 640,
) -> dict[str, Any] | None:
    scale = max(1.0, frame_w / 640.0)
    snap_margin = SNAP_MARGIN * scale
    release_margin = RELEASE_MARGIN * scale
    best_ball = None
    best_score = float("inf")

    for ball in detections:
        dist = math.hypot(ball["x"] - cx, ball["y"] - cy)
        is_cur = ball["id"] == current_hover_id

        if aim_assist_on:
            limit = ball["r"] + (release_margin if is_cur else snap_margin)
            bonus = 24.0 * scale if is_cur else 0.0
        else:
            limit = ball["r"] + 14.0 * scale
            bonus = 0.0

        if dist <= limit:
            score = dist - bonus
            if score < best_score:
                best_score = score
                best_ball = ball

    return best_ball


def resolve_locked_ball(
    detections: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    locked_id: str | None,
    last_known_pos: tuple[float, float] | None,
    locked_color: str | None = "YELLOW",
    frame_w: int = 640,
) -> dict[str, Any] | None:
    if locked_id is None or not detections:
        return None
    if locked_id in by_id:
        return by_id[locked_id]
    if last_known_pos is None:
        return None

    scale = max(1.0, frame_w / 640.0)
    max_dist = STICKY_MATCH_DIST_PX * scale
    lx, ly = last_known_pos
    best = None
    best_score = float("inf")
    for det in detections:
        d = math.hypot(det["x"] - lx, det["y"] - ly)
        if d > max_dist:
            continue
        same_color = locked_color is not None and det["id"].endswith(f"_{locked_color}")
        score = d - (35.0 * scale if same_color else 0.0)
        if score < best_score:
            best_score = score
            best = det
    return best


def draw_hand_skeleton(frame: np.ndarray, landmarks: list[Any], color: tuple[int, int, int]) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for idx, p in enumerate(pts):
        r = 5 if idx in (4, 8, 12, 16, 20) else 3
        cv2.circle(frame, p, r, (255, 255, 255) if idx == 8 else color, -1, cv2.LINE_AA)


class HandGestureEngine:
    """Stateful MediaPipe HandLandmarker wrapper producing pointer, fist-lock, and circle-turn events."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Missing MediaPipe model: {self.model_path}")

        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.60,
            min_tracking_confidence=0.60,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = 0
        self.reset_state()

    def reset_state(self) -> None:
        self.fist_closed_streak = 0
        self.fist_open_streak = 0
        self.right_fist_latched = False
        self.cursor_pt: list[float] | None = None
        self.prev_left_wrist: tuple[float, float] | None = None
        self.circle_history: deque[tuple[float, float, float]] = deque(maxlen=24)
        self.last_circle_time = 0.0
        self.turn_banner_text = ""
        self.turn_banner_until = 0.0

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def process_frame(
        self,
        raw_bgr: np.ndarray,
        target_w: int,
        target_h: int,
        now_mono: float,
        *,
        render_preview: bool = False,
        locked_id: str | None = None,
    ) -> dict[str, Any]:
        """Mirror webcam frame, detect both hands, draw gesture overlays when requested, and return state."""
        cam_frame = cv2.flip(raw_bgr, 1)
        cam_frame = cv2.resize(cam_frame, (CAM_W, CAM_H))

        rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(now_mono * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        res = self._landmarker.detect_for_video(mp_img, ts_ms)
        left_lms, right_lms = assign_hands(
            res.hand_landmarks, res.handedness, self.prev_left_wrist, CAM_W, CAM_H
        )

        # Right-hand fist latch hysteresis
        if right_lms is not None and is_closed_fist(right_lms):
            self.fist_closed_streak += 1
            self.fist_open_streak = 0
            if self.fist_closed_streak >= FIST_LOCK_FRAMES:
                self.right_fist_latched = True
        else:
            if right_lms is not None:
                self.fist_open_streak += 1
            self.fist_closed_streak = 0
            if self.fist_open_streak >= FIST_RELEASE_FRAMES:
                self.right_fist_latched = False

        while self.circle_history and (now_mono - self.circle_history[0][2]) > CIRCLE_MAX_AGE_SEC:
            self.circle_history.popleft()

        pointer_active = False
        index_only_active = False
        circle_gesture: tuple[str, float] | None = None

        if left_lms is not None:
            pointer_active = True
            self.prev_left_wrist = (left_lms[0].x * CAM_W, left_lms[0].y * CAM_H)

            raw_x, raw_y = map_cam_to_canvas(left_lms[8].x, left_lms[8].y, target_w, target_h)
            index_only_active = is_index_only_pose(left_lms)

            speed_ref = SPEED_REF_PX * max(1.0, target_w / 640.0)
            if self.cursor_pt is None:
                self.cursor_pt = [raw_x, raw_y]
            else:
                jump = math.hypot(raw_x - self.cursor_pt[0], raw_y - self.cursor_pt[1])
                speed_ratio = min(1.0, jump / speed_ref)
                alpha = MIN_ALPHA + (MAX_ALPHA - MIN_ALPHA) * speed_ratio
                self.cursor_pt[0] += (raw_x - self.cursor_pt[0]) * alpha
                self.cursor_pt[1] += (raw_y - self.cursor_pt[1]) * alpha

            if index_only_active:
                self.circle_history.append((left_lms[8].x, left_lms[8].y, now_mono))
            else:
                self.circle_history.clear()
        else:
            self.cursor_pt = None
            self.prev_left_wrist = None
            self.circle_history.clear()

        if index_only_active and (now_mono - self.last_circle_time) >= CIRCLE_COOLDOWN_SEC:
            turn_dir, sweep_rad = detect_circle_direction(self.circle_history)
            if turn_dir is not None:
                self.last_circle_time = now_mono
                self.circle_history.clear()
                self.turn_banner_text = f"{turn_dir} ({sweep_rad:+.2f} rad)"
                self.turn_banner_until = now_mono + 1.5
                circle_gesture = (turn_dir, round(sweep_rad, 2))

        if render_preview:
            accent_bgr = (222, 168, 78)   # matches #4ea8de single-color theme
            bright_bgr = (245, 224, 180)
            muted_bgr = (165, 175, 190)

            # Active mapping box
            bx1, by1 = int(CAM_MARGIN_X * CAM_W), int(CAM_MARGIN_Y * CAM_H)
            bx2, by2 = int((1.0 - CAM_MARGIN_X) * CAM_W), int((1.0 - CAM_MARGIN_Y) * CAM_H)
            cv2.rectangle(cam_frame, (bx1, by1), (bx2, by2), (75, 86, 104), 1)

            # Draw left hand skeleton, fingertip pointer, and circle trail
            if left_lms is not None:
                draw_hand_skeleton(cam_frame, left_lms, accent_bgr)
                cam_tip_x, cam_tip_y = int(left_lms[8].x * CAM_W), int(left_lms[8].y * CAM_H)
                cv2.circle(cam_frame, (cam_tip_x, cam_tip_y), 9, accent_bgr, -1, cv2.LINE_AA)
                cv2.circle(cam_frame, (cam_tip_x, cam_tip_y), 14, bright_bgr, 2, cv2.LINE_AA)
                mode_str = "LEFT-CIRCLE" if index_only_active else "LEFT-POINTER"
                cv2.putText(
                    cam_frame,
                    mode_str,
                    (min(CAM_W - 150, cam_tip_x + 14), max(54, cam_tip_y + 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    bright_bgr,
                    2,
                    cv2.LINE_AA,
                )

            # Draw live round-finger motion trail
            if len(self.circle_history) >= 2:
                trail_pts = [(int(px * CAM_W), int(py * CAM_H)) for px, py, _ in self.circle_history]
                for i in range(1, len(trail_pts)):
                    thick = 2 if i < len(trail_pts) - 4 else 3
                    cv2.line(cam_frame, trail_pts[i - 1], trail_pts[i], bright_bgr, thick, cv2.LINE_AA)

            # Draw right hand skeleton and fist-lock badge
            if right_lms is not None:
                r_col = accent_bgr if self.right_fist_latched else muted_bgr
                draw_hand_skeleton(cam_frame, right_lms, r_col)
                rw_x, rw_y = int(right_lms[0].x * CAM_W), int(right_lms[0].y * CAM_H)
                r_tag = "RIGHT-LOCK (FIST)" if self.right_fist_latched else "RIGHT-LOCK (OPEN)"
                cv2.circle(cam_frame, (rw_x, rw_y), 10, r_col, -1, cv2.LINE_AA)
                cv2.putText(
                    cam_frame,
                    r_tag,
                    (max(10, min(CAM_W - 190, rw_x - 65)), max(56, rw_y - 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    bright_bgr if self.right_fist_latched else muted_bgr,
                    2,
                    cv2.LINE_AA,
                )

            # Top gesture status / trigger banner
            if now_mono < self.turn_banner_until and self.turn_banner_text:
                status_msg = f"TURN TRIGGER: {self.turn_banner_text}"
                banner_bg = (52, 36, 18)
                txt_col = bright_bgr
            elif locked_id is not None:
                status_msg = f"LOCKED {locked_id} | OPEN RIGHT HAND TO UNLOCK"
                banner_bg = (30, 26, 18)
                txt_col = accent_bgr
            else:
                status_msg = "L-INDEX: POINTER / CIRCLE | R-FIST: LOCK BALL"
                banner_bg = (14, 17, 22)
                txt_col = muted_bgr
            cv2.rectangle(cam_frame, (0, 0), (CAM_W, 34), banner_bg, -1)
            cv2.putText(
                cam_frame,
                status_msg,
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                txt_col,
                2,
                cv2.LINE_AA,
            )

        return {
            "frame": cam_frame if render_preview else None,
            "left_detected": left_lms is not None,
            "right_detected": right_lms is not None,
            "pointer_active": pointer_active,
            "index_only_active": index_only_active,
            "cursor_pt": list(self.cursor_pt) if self.cursor_pt is not None else None,
            "right_fist_latched": self.right_fist_latched,
            "circle_gesture": circle_gesture,
        }
