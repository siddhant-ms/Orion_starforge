"""Real-time dual-hand MediaPipe gesture recognition for Taurus ball targeting & field scanning.

Hand roles:
  - Left hand index finger                      -> smooth magnetic pointer across the live Pi feed
  - Right hand closed fist                      -> latches onto the hovered yellow ball (open right hand unlocks)
  - Right hand OPEN-CLOSE-OPEN-CLOSE-OPEN-CLOSE -> emits SCAN_FIELD_TRIGGER to slowly scan the field
                                                   with 15-degree pan steps + tilt look-around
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

# Right-hand OPEN -> CLOSE -> OPEN -> CLOSE -> OPEN -> CLOSE field-scan gesture
SCAN_TRIGGER_NAME = "SCAN_FIELD_TRIGGER"
SCAN_PULSE_SEQUENCE: tuple[str, ...] = ("OPEN", "CLOSE", "OPEN", "CLOSE", "OPEN", "CLOSE")
SCAN_PULSE_DEBOUNCE_FRAMES = 2
SCAN_PULSE_WINDOW_SEC = 5.0
SCAN_HAND_LOSS_RESET_SEC = 0.75
SCAN_TRIGGER_COOLDOWN_SEC = 3.0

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


def is_open_hand(landmarks: list[Any]) -> bool:
    if is_closed_fist(landmarks):
        return False
    _, flags = get_finger_states(landmarks)
    return (flags["idx"] + flags["mid"] + flags["ring"] + flags["pinky"]) >= 3


def is_index_only_pose(landmarks: list[Any]) -> bool:
    _, flags = get_finger_states(landmarks)
    return (
        flags["idx"] == 1
        and flags["mid"] == 0
        and flags["ring"] == 0
        and flags["pinky"] == 0
    )


def classify_open_close_state(landmarks: list[Any]) -> str | None:
    """Return 'CLOSE' for closed fist, 'OPEN' for open palm, or None while pointing/mid-transition."""
    if is_open_hand(landmarks):
        return "OPEN"
    if is_closed_fist(landmarks) and not is_index_only_pose(landmarks):
        return "CLOSE"
    return None


class OpenClosePulseDetector:
    """Debounced detector for OPEN -> CLOSE -> OPEN -> CLOSE -> OPEN -> CLOSE hand gesture."""

    def __init__(
        self,
        sequence: tuple[str, ...] = SCAN_PULSE_SEQUENCE,
        debounce_frames: int = SCAN_PULSE_DEBOUNCE_FRAMES,
        window_sec: float = SCAN_PULSE_WINDOW_SEC,
        hand_loss_reset_sec: float = SCAN_HAND_LOSS_RESET_SEC,
        cooldown_sec: float = SCAN_TRIGGER_COOLDOWN_SEC,
    ) -> None:
        self.sequence = sequence
        self.debounce_frames = max(1, int(debounce_frames))
        self.window_sec = float(window_sec)
        self.hand_loss_reset_sec = float(hand_loss_reset_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.reset()

    def reset(self) -> None:
        self._stable_state: str | None = None
        self._candidate_state: str | None = None
        self._candidate_streak = 0
        self._transitions: deque[tuple[str, float]] = deque(maxlen=16)
        self._last_hand_seen: float | None = None
        self._last_trigger_ts = -1e9

    def _matched_prefix_len(self) -> int:
        states = [s for s, _ in self._transitions]
        seq_len = len(self.sequence)
        max_k = min(len(states), seq_len)
        for k in range(max_k, 0, -1):
            if tuple(states[-k:]) == self.sequence[:k]:
                return k
        return 0

    def update(self, raw_state: str | None, now_mono: float, *, hand_present: bool = True) -> dict[str, Any]:
        """Feed per-frame 'OPEN' / 'CLOSE' / None state and return trigger + progress info."""
        if not hand_present:
            if self._last_hand_seen is not None and (now_mono - self._last_hand_seen) > self.hand_loss_reset_sec:
                self._transitions.clear()
                self._stable_state = None
                self._candidate_state = None
                self._candidate_streak = 0
            steps = self._matched_prefix_len()
            return {
                "triggered": False,
                "steps": steps,
                "cycles": steps // 2,
                "progress": round(steps / len(self.sequence), 2),
                "stable_state": self._stable_state,
            }

        self._last_hand_seen = now_mono

        # Drop stale transitions outside the rolling gesture window
        while self._transitions and (now_mono - self._transitions[0][1]) > self.window_sec:
            self._transitions.popleft()

        if raw_state in ("OPEN", "CLOSE"):
            if raw_state == self._candidate_state:
                self._candidate_streak += 1
            else:
                self._candidate_state = raw_state
                self._candidate_streak = 1

            if self._candidate_streak >= self.debounce_frames and raw_state != self._stable_state:
                self._stable_state = raw_state
                self._transitions.append((raw_state, now_mono))

        steps = self._matched_prefix_len()
        triggered = False
        if steps >= len(self.sequence) and (now_mono - self._last_trigger_ts) >= self.cooldown_sec:
            triggered = True
            self._last_trigger_ts = now_mono
            self._transitions.clear()
            steps = len(self.sequence)

        return {
            "triggered": triggered,
            "steps": steps,
            "cycles": steps // 2,
            "progress": round(steps / len(self.sequence), 2),
            "stable_state": self._stable_state,
        }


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
    """Stateful MediaPipe HandLandmarker wrapper producing pointer, fist-lock, and open-close x3 scan trigger."""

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
        self.pulse_detector = OpenClosePulseDetector()
        self.reset_state()

    def reset_state(self) -> None:
        self.fist_closed_streak = 0
        self.fist_open_streak = 0
        self.right_fist_latched = False
        self.cursor_pt: list[float] | None = None
        self.prev_left_wrist: tuple[float, float] | None = None
        self.pulse_detector.reset()
        self.trigger_banner_text = ""
        self.trigger_banner_until = 0.0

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

        # Right-hand fist latch hysteresis (for locking hovered ball)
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

        # Right-hand OPEN -> CLOSE -> OPEN -> CLOSE -> OPEN -> CLOSE scan trigger
        raw_oc = classify_open_close_state(right_lms) if right_lms is not None else None
        pulse = self.pulse_detector.update(raw_oc, now_mono, hand_present=(right_lms is not None))
        scan_trigger: str | None = None
        if pulse["triggered"]:
            scan_trigger = SCAN_TRIGGER_NAME
            self.trigger_banner_text = "SCAN FIELD TRIGGERED (OPEN-CLOSE x3)"
            self.trigger_banner_until = now_mono + 2.2

        # Left hand: magnetic pointer
        pointer_active = False
        if left_lms is not None:
            pointer_active = True
            self.prev_left_wrist = (left_lms[0].x * CAM_W, left_lms[0].y * CAM_H)

            raw_x, raw_y = map_cam_to_canvas(left_lms[8].x, left_lms[8].y, target_w, target_h)
            speed_ref = SPEED_REF_PX * max(1.0, target_w / 640.0)
            if self.cursor_pt is None:
                self.cursor_pt = [raw_x, raw_y]
            else:
                jump = math.hypot(raw_x - self.cursor_pt[0], raw_y - self.cursor_pt[1])
                speed_ratio = min(1.0, jump / speed_ref)
                alpha = MIN_ALPHA + (MAX_ALPHA - MIN_ALPHA) * speed_ratio
                self.cursor_pt[0] += (raw_x - self.cursor_pt[0]) * alpha
                self.cursor_pt[1] += (raw_y - self.cursor_pt[1]) * alpha
        else:
            self.cursor_pt = None
            self.prev_left_wrist = None

        if render_preview:
            accent_bgr = (222, 168, 78)   # matches #4ea8de single-color theme
            bright_bgr = (245, 224, 180)
            muted_bgr = (165, 175, 190)

            # Active mapping box
            bx1, by1 = int(CAM_MARGIN_X * CAM_W), int(CAM_MARGIN_Y * CAM_H)
            bx2, by2 = int((1.0 - CAM_MARGIN_X) * CAM_W), int((1.0 - CAM_MARGIN_Y) * CAM_H)
            cv2.rectangle(cam_frame, (bx1, by1), (bx2, by2), (75, 86, 104), 1)

            # Draw left hand skeleton & fingertip pointer
            if left_lms is not None:
                draw_hand_skeleton(cam_frame, left_lms, accent_bgr)
                cam_tip_x, cam_tip_y = int(left_lms[8].x * CAM_W), int(left_lms[8].y * CAM_H)
                cv2.circle(cam_frame, (cam_tip_x, cam_tip_y), 9, accent_bgr, -1, cv2.LINE_AA)
                cv2.circle(cam_frame, (cam_tip_x, cam_tip_y), 14, bright_bgr, 2, cv2.LINE_AA)
                cv2.putText(
                    cam_frame,
                    "LEFT-POINTER",
                    (min(CAM_W - 150, cam_tip_x + 14), max(54, cam_tip_y + 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    bright_bgr,
                    2,
                    cv2.LINE_AA,
                )

            # Draw right hand skeleton, fist/open badge, and 3-cycle open-close pulse meter
            if right_lms is not None:
                r_col = accent_bgr if (self.right_fist_latched or pulse["steps"] >= 2) else muted_bgr
                draw_hand_skeleton(cam_frame, right_lms, r_col)
                rw_x, rw_y = int(right_lms[0].x * CAM_W), int(right_lms[0].y * CAM_H)
                state_lbl = "FIST" if self.right_fist_latched else (pulse["stable_state"] or "OPEN")
                if pulse["steps"] >= 2:
                    r_tag = f"RIGHT ({state_lbl}) SCAN {pulse['cycles']}/3"
                else:
                    r_tag = f"RIGHT ({state_lbl})"
                cv2.circle(cam_frame, (rw_x, rw_y), 10, r_col, -1, cv2.LINE_AA)
                tx = max(10, min(CAM_W - 230, rw_x - 75))
                ty = max(56, rw_y - 20)
                cv2.putText(
                    cam_frame,
                    r_tag,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    bright_bgr if (self.right_fist_latched or pulse["steps"] >= 2) else muted_bgr,
                    2,
                    cv2.LINE_AA,
                )
                # 6-step OPEN/CLOSE progress pips (O-C O-C O-C)
                if pulse["steps"] > 0:
                    pip_y = min(CAM_H - 12, ty + 14)
                    for i in range(len(SCAN_PULSE_SEQUENCE)):
                        px = tx + i * 18
                        filled = i < pulse["steps"]
                        col = bright_bgr if filled else (70, 80, 96)
                        cv2.circle(cam_frame, (px + 5, pip_y), 5, col, -1 if filled else 1, cv2.LINE_AA)

            # Top gesture status / trigger banner
            if now_mono < self.trigger_banner_until and self.trigger_banner_text:
                status_msg = f"TRIGGER: {self.trigger_banner_text}"
                banner_bg = (52, 36, 18)
                txt_col = bright_bgr
            elif locked_id is not None:
                status_msg = f"LOCKED {locked_id} | OPEN RIGHT HAND TO UNLOCK"
                banner_bg = (30, 26, 18)
                txt_col = accent_bgr
            else:
                status_msg = "L-PTR: AIM | R-FIST: LOCK | R-HAND OPEN-CLOSE x3: SCAN FIELD"
                banner_bg = (14, 17, 22)
                txt_col = muted_bgr
            cv2.rectangle(cam_frame, (0, 0), (CAM_W, 34), banner_bg, -1)
            cv2.putText(
                cam_frame,
                status_msg,
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                txt_col,
                2,
                cv2.LINE_AA,
            )

        return {
            "frame": cam_frame if render_preview else None,
            "left_detected": left_lms is not None,
            "right_detected": right_lms is not None,
            "pointer_active": pointer_active,
            "index_only_active": False,
            "scan_pulse_steps": pulse["steps"],
            "scan_pulse_cycles": pulse["cycles"],
            "scan_pulse_progress": pulse["progress"],
            "cursor_pt": list(self.cursor_pt) if self.cursor_pt is not None else None,
            "right_fist_latched": self.right_fist_latched,
            "scan_trigger": scan_trigger,
        }
