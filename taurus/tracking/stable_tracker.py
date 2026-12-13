"""Minimal deadband pan-tilt ball tracker: move ONLY when a confirmed ball leaves the deadband.

THE ONLY BEHAVIOUR:
  1. NO BALL = NO MOVEMENT. Camera stays completely still, with no servo pulses.
  2. Ball enters view: confirm over 5 consecutive frames (zero movement while confirming).
  3. Ball inside deadband (central 30% width x 50% height, 384x360 @ 1280x720) = NO MOVEMENT.
  4. Ball outside deadband for 3 consecutive frames: move smoothly (proportional to distance from
     centre, small single-servo steps, ignoring < 2 deg) until back inside the inner 80% of the
     deadband. Pan and tilt are judged separately.
  5. Ball gone: stop immediately and stay at the current position. No exit-following, no return
     home, no sweeping, no searching.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from taurus.tracking.boundary_tracker import AsyncPiServoSender

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "tracker_config.json"


class TrackerState(str, Enum):
    IDLE = "IDLE"          # No confirmed ball (empty or confirming 1..4/5) -> NO MOVEMENT
    CENTERED = "CENTERED"  # Confirmed ball inside deadband -> NO MOVEMENT
    TRACKING = "TRACKING"  # Confirmed ball outside deadband >= 3 frames -> smooth correction


@dataclass
class BallCandidate:
    """Normalized ball detection passed into StableBallTracker."""

    x: float
    y: float
    radius: float | None = None
    area: float | None = None
    circularity: float | None = None


@dataclass
class StableTrackerConfig:
    """All thresholds, deadband bounds, servo limits, and invert flags from tracker_config.json."""

    # Pi networking
    pi_host: str = "pihost.local"
    pi_stream_port: int = 7123
    pi_servo_port: int = 7124

    # Camera geometry
    frame_width: int = 1280
    frame_height: int = 720
    fps: int = 30
    fov_h_deg: float = 102.0
    fov_v_deg: float = 67.0

    # Detection & blob validation (exact Pi Cam 3 Wide zip defaults)
    hsv_lower: tuple[int, int, int] = (16, 75, 75)
    hsv_upper: tuple[int, int, int] = (40, 255, 255)
    min_area_px: float = 120.0
    min_radius_px: float = 6.0
    max_radius_px: float = 340.0
    min_circularity: float = 0.65
    min_solidity: float = 0.85
    min_extent: float = 0.65
    max_extent: float = 0.89
    min_fill_ratio: float = 0.66
    min_aspect_ratio: float = 0.70
    max_jump_px: float = 200.0

    # Pure deadband tracking rules
    confirm_frames: int = 5
    pos_alpha: float = 0.45
    deadband_width_fraction: float = 0.30
    deadband_height_fraction: float = 0.50
    deadband_inner_fraction: float = 0.80
    outside_confirm_frames: int = 3

    # Servo limits (world coords: +pan=right, +tilt=up), invert flags, speed & idle PWM stop
    enable_tilt_tracking: bool = False  # Pan-only by default: never auto-tilt toward ball
    pan_limits_deg: tuple[float, float] = (-90.0, 90.0)
    tilt_limits_deg: tuple[float, float] = (-90.0, 90.0)
    invert_pan: bool = False
    invert_tilt: bool = False
    min_move_deg: float = 2.0
    kp_pan: float = 0.28
    kp_tilt: float = 0.28
    max_step_deg: float = 6.0
    step_interval_s: float = 0.16
    max_speed_deg_s: float = 90.0
    max_accel_deg_s2: float = 240.0
    detach_pan_when_idle: bool = True
    detach_tilt_when_idle: bool = True
    detach_idle_s: float = 0.25
    one_servo_at_a_time: bool = True

    def world_to_hw_limits(
        self,
        world_limits: tuple[float, float],
        invert: bool,
    ) -> tuple[float, float]:
        lo, hi = float(world_limits[0]), float(world_limits[1])
        return (-hi, -lo) if invert else (lo, hi)

    def servo_calibrate_payload(self) -> dict[str, Any]:
        """Return UDP calibrate payload syncing limits, speed/accel, and idle PWM stop to Pi."""
        hw_pan = self.world_to_hw_limits(self.pan_limits_deg, self.invert_pan)
        hw_tilt = self.world_to_hw_limits(self.tilt_limits_deg, self.invert_tilt)
        return {
            "type": "calibrate",
            "pan_limits": [hw_pan[0], hw_pan[1]],
            "tilt_limits": [hw_tilt[0], hw_tilt[1]],
            "invert_pan": False,
            "invert_tilt": False,
            "slew_deg_per_sec": self.max_speed_deg_s,
            "max_accel_deg_s2": self.max_accel_deg_s2,
            "detach_pan_idle": self.detach_pan_when_idle,
            "detach_tilt_idle": self.detach_tilt_when_idle,
            "detach_idle_s": self.detach_idle_s,
            "one_servo_at_a_time": self.one_servo_at_a_time,
        }


def load_stable_tracker_config(path: str | Path | None = None) -> StableTrackerConfig:
    """Load StableTrackerConfig from JSON, falling back to safe defaults."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    cfg = StableTrackerConfig()
    if not cfg_path.exists():
        return cfg

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    pi = raw.get("pi", {})
    cam = raw.get("camera", {})
    det = raw.get("detection", {})
    tr = raw.get("tracking", {})
    sv = raw.get("servo", {})

    cfg.pi_host = str(pi.get("host", cfg.pi_host))
    cfg.pi_stream_port = int(pi.get("stream_port", cfg.pi_stream_port))
    cfg.pi_servo_port = int(pi.get("servo_port", cfg.pi_servo_port))

    cfg.frame_width = int(cam.get("width", cfg.frame_width))
    cfg.frame_height = int(cam.get("height", cfg.frame_height))
    cfg.fps = int(cam.get("fps", cfg.fps))
    cfg.fov_h_deg = float(cam.get("fov_h_deg", cfg.fov_h_deg))
    cfg.fov_v_deg = float(cam.get("fov_v_deg", cfg.fov_v_deg))

    if "hsv_lower" in det:
        cfg.hsv_lower = tuple(int(v) for v in det["hsv_lower"])  # type: ignore[assignment]
    if "hsv_upper" in det:
        cfg.hsv_upper = tuple(int(v) for v in det["hsv_upper"])  # type: ignore[assignment]
    for k in (
        "min_area_px",
        "min_radius_px",
        "max_radius_px",
        "min_circularity",
        "min_solidity",
        "min_extent",
        "max_extent",
        "min_fill_ratio",
        "min_aspect_ratio",
        "max_jump_px",
    ):
        if k in det:
            setattr(cfg, k, float(det[k]))

    cfg.confirm_frames = max(1, int(tr.get("confirm_frames", cfg.confirm_frames)))
    cfg.pos_alpha = float(tr.get("pos_alpha", cfg.pos_alpha))
    cfg.deadband_width_fraction = float(tr.get("deadband_width_fraction", cfg.deadband_width_fraction))
    cfg.deadband_height_fraction = float(tr.get("deadband_height_fraction", cfg.deadband_height_fraction))
    cfg.deadband_inner_fraction = float(tr.get("deadband_inner_fraction", cfg.deadband_inner_fraction))
    cfg.outside_confirm_frames = max(1, int(tr.get("outside_confirm_frames", cfg.outside_confirm_frames)))

    if "pan_limits_deg" in sv:
        cfg.pan_limits_deg = (float(sv["pan_limits_deg"][0]), float(sv["pan_limits_deg"][1]))
    if "tilt_limits_deg" in sv:
        cfg.tilt_limits_deg = (float(sv["tilt_limits_deg"][0]), float(sv["tilt_limits_deg"][1]))
    cfg.invert_pan = bool(sv.get("invert_pan", cfg.invert_pan))
    cfg.invert_tilt = bool(sv.get("invert_tilt", cfg.invert_tilt))
    for k in (
        "min_move_deg",
        "kp_pan",
        "kp_tilt",
        "max_step_deg",
        "step_interval_s",
        "max_speed_deg_s",
        "max_accel_deg_s2",
        "detach_idle_s",
    ):
        if k in sv:
            setattr(cfg, k, float(sv[k]))
    for k in (
        "enable_tilt_tracking",
        "detach_pan_when_idle",
        "detach_tilt_when_idle",
        "one_servo_at_a_time",
    ):
        if k in sv:
            setattr(cfg, k, bool(sv[k]))

    return cfg


@dataclass
class MoveCommand:
    """Single-axis servo correction emitted ONLY when a confirmed ball is outside the deadband."""

    state: TrackerState
    axis: str  # "pan" | "tilt"
    d_pan_deg: float
    d_tilt_deg: float
    reason: str
    timestamp: float


@dataclass
class TrackerSnapshot:
    """Read-only telemetry for overlays, dashboard, and tests."""

    state: TrackerState
    smoothed_pos: tuple[float, float] | None
    confirm_count: int
    confirm_target: int
    pan_outside_frames: int
    tilt_outside_frames: int
    pan_deg: float
    tilt_deg: float
    deadband_w_fraction: float
    deadband_h_fraction: float
    deadband_inner_fraction: float
    last_reason: str
    last_command: MoveCommand | None
    enable_tilt_tracking: bool = False


def _coerce_candidates(
    balls: list[Any] | None,
    ball_pos: tuple[float, float] | None,
    *,
    area: float | None = None,
    circularity: float | None = None,
    radius: float | None = None,
) -> list[BallCandidate]:
    out: list[BallCandidate] = []
    if balls is not None:
        for item in balls:
            if isinstance(item, BallCandidate):
                out.append(item)
            elif isinstance(item, dict):
                out.append(
                    BallCandidate(
                        x=float(item["x"]),
                        y=float(item["y"]),
                        radius=float(item["r"]) if "r" in item and item["r"] is not None else None,
                        area=float(item["area"]) if "area" in item and item["area"] is not None else None,
                        circularity=float(item["circularity"])
                        if "circularity" in item and item["circularity"] is not None
                        else None,
                    )
                )
            elif hasattr(item, "center_x") and hasattr(item, "center_y"):
                out.append(
                    BallCandidate(
                        x=float(item.center_x),
                        y=float(item.center_y),
                        radius=float(getattr(item, "radius", 0.0)) or None,
                        area=float(getattr(item, "area", 0.0)) or None,
                        circularity=float(getattr(item, "circularity", 0.0)) or None,
                    )
                )
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                out.append(BallCandidate(x=float(item[0]), y=float(item[1])))
    elif ball_pos is not None:
        out.append(
            BallCandidate(
                x=float(ball_pos[0]),
                y=float(ball_pos[1]),
                radius=radius,
                area=area,
                circularity=circularity,
            )
        )
    return out


class StableBallTracker:
    """Minimal deadband ball tracker.

    - NO BALL = NO MOVEMENT.
    - Confirm ball over 5 consecutive frames before any movement is allowed.
    - Inside central 30% W x 50% H deadband = NO MOVEMENT.
    - Outside for 3 consecutive frames = smooth single-servo proportional steps until inside
      the inner 80% of the deadband (ignoring corrections < 2 deg).
    - Ball gone = stop immediately and stay at current position.
    """

    def __init__(
        self,
        config: StableTrackerConfig | None = None,
        sender: AsyncPiServoSender | None = None,
    ) -> None:
        self.config = config or load_stable_tracker_config()
        self.sender = sender

        self.state: TrackerState = TrackerState.IDLE
        self._sx: float | None = None
        self._sy: float | None = None
        self._last_raw_x: float | None = None
        self._last_raw_y: float | None = None

        self._confirm_count: int = 0
        self._pan_outside_frames: int = 0
        self._tilt_outside_frames: int = 0
        self._pan_moving: bool = False
        self._tilt_moving: bool = False

        # World-coordinate servo pose (+pan=right, +tilt=up)
        self._pan_world: float = 0.0
        self._tilt_world: float = 0.0
        self._last_move_ts: float = -1e9

        self.last_reason: str = "IDLE: no ball — servos still"
        self.last_command: MoveCommand | None = None
        self.move_log: deque[str] = deque(maxlen=150)

    def reset(self) -> None:
        """Stop immediately and stay at the current servo position (zero servo commands)."""
        self.state = TrackerState.IDLE
        self._sx = None
        self._sy = None
        self._last_raw_x = None
        self._last_raw_y = None
        self._confirm_count = 0
        self._pan_outside_frames = 0
        self._tilt_outside_frames = 0
        self._pan_moving = False
        self._tilt_moving = False
        self.last_reason = "IDLE: no ball — servos still"

    def _filter_valid(self, cands: list[BallCandidate]) -> list[BallCandidate]:
        cfg = self.config
        valid: list[BallCandidate] = []
        for c in cands:
            if c.area is not None and c.area < cfg.min_area_px:
                continue
            if c.circularity is not None and c.circularity < cfg.min_circularity:
                continue
            if c.radius is not None and (c.radius < cfg.min_radius_px or c.radius > cfg.max_radius_px):
                continue
            valid.append(c)
        return valid

    def _pick_target(self, valid: list[BallCandidate]) -> BallCandidate | None:
        if not valid:
            return None
        if self._last_raw_x is not None and self._last_raw_y is not None:
            best = None
            best_d = self.config.max_jump_px
            for c in valid:
                d = math.hypot(c.x - self._last_raw_x, c.y - self._last_raw_y)
                if d <= best_d:
                    best_d = d
                    best = c
            return best
        return max(
            valid,
            key=lambda c: c.area
            if c.area is not None
            else (math.pi * c.radius * c.radius if c.radius is not None else 1.0),
        )

    def _emit_step(self, *, axis: str, world_delta_deg: float, reason: str, now: float) -> MoveCommand | None:
        cfg = self.config
        if abs(world_delta_deg) < cfg.min_move_deg:
            return None

        if axis == "pan":
            lo, hi = cfg.pan_limits_deg
            new_w = max(lo, min(hi, self._pan_world + world_delta_deg))
            actual_w = new_w - self._pan_world
            if abs(actual_w) < cfg.min_move_deg:
                return None
            self._pan_world = new_w
            hw_delta = -actual_w if cfg.invert_pan else actual_w
            d_pan, d_tilt = round(hw_delta, 2), 0.0
        else:
            lo, hi = cfg.tilt_limits_deg
            new_w = max(lo, min(hi, self._tilt_world + world_delta_deg))
            actual_w = new_w - self._tilt_world
            if abs(actual_w) < cfg.min_move_deg:
                return None
            self._tilt_world = new_w
            hw_delta = -actual_w if cfg.invert_tilt else actual_w
            d_pan, d_tilt = 0.0, round(hw_delta, 2)

        self._last_move_ts = now
        cmd = MoveCommand(
            state=self.state,
            axis=axis,
            d_pan_deg=d_pan,
            d_tilt_deg=d_tilt,
            reason=reason,
            timestamp=now,
        )
        self.last_command = cmd
        self.last_reason = reason
        self.move_log.append(reason)

        if self.sender is not None:
            self.sender.send_async(
                {
                    "type": "delta",
                    "d_pan_deg": d_pan,
                    "d_tilt_deg": d_tilt,
                    "zone": f"DEADBAND_{axis.upper()}",
                    "reason": reason,
                    "t": now,
                }
            )
        return cmd

    def update(
        self,
        *,
        ball_pos: tuple[float, float] | None = None,
        balls: list[Any] | None = None,
        frame_w: int,
        frame_h: int,
        now: float,
        pan_deg: float | None = None,
        tilt_deg: float | None = None,
        area: float | None = None,
        circularity: float | None = None,
        radius: float | None = None,
    ) -> MoveCommand | None:
        """Process one video frame. Returns a single-axis MoveCommand or None (stay still)."""
        cfg = self.config

        if pan_deg is not None:
            self._pan_world = -float(pan_deg) if cfg.invert_pan else float(pan_deg)
        if tilt_deg is not None:
            self._tilt_world = -float(tilt_deg) if cfg.invert_tilt else float(tilt_deg)

        valid = self._filter_valid(
            _coerce_candidates(balls, ball_pos, area=area, circularity=circularity, radius=radius)
        )
        target = self._pick_target(valid)

        # Rule 1 & Rule 5: NO BALL or BALL GONE -> stop immediately and stay at current position!
        if target is None:
            self.reset()
            return None

        # Update smoothed position
        self._last_raw_x = target.x
        self._last_raw_y = target.y
        if self._sx is None or self._sy is None:
            self._sx, self._sy = target.x, target.y
        else:
            a = max(0.05, min(1.0, cfg.pos_alpha))
            self._sx = a * target.x + (1.0 - a) * self._sx
            self._sy = a * target.y + (1.0 - a) * self._sy

        # Rule 2: Confirm ball over 5 consecutive frames before allowing ANY movement
        self._confirm_count += 1
        if self._confirm_count < cfg.confirm_frames:
            self.state = TrackerState.IDLE
            self.last_reason = f"IDLE: confirming ball ({self._confirm_count}/{cfg.confirm_frames} frames) — still"
            return None

        # Rule 3 & Rule 4: Deadband check (30% width x 50% height; inner 80% stop hysteresis)
        cx = 0.5 * float(frame_w)
        cy = 0.5 * float(frame_h)
        db_hw = 0.5 * cfg.deadband_width_fraction * float(frame_w)
        db_hh = 0.5 * cfg.deadband_height_fraction * float(frame_h)
        in_hw = cfg.deadband_inner_fraction * db_hw
        in_hh = cfg.deadband_inner_fraction * db_hh

        dx = self._sx - cx
        dy = self._sy - cy

        # Judge PAN separately
        if abs(dx) > db_hw:
            self._pan_outside_frames += 1
            if self._pan_outside_frames >= cfg.outside_confirm_frames:
                self._pan_moving = True
        elif abs(dx) <= in_hw:
            self._pan_outside_frames = 0
            self._pan_moving = False
        else:
            self._pan_outside_frames = 0

        # Judge TILT separately ONLY if dynamic tilt tracking is explicitly enabled
        if cfg.enable_tilt_tracking:
            if abs(dy) > db_hh:
                self._tilt_outside_frames += 1
                if self._tilt_outside_frames >= cfg.outside_confirm_frames:
                    self._tilt_moving = True
            elif abs(dy) <= in_hh:
                self._tilt_outside_frames = 0
                self._tilt_moving = False
            else:
                self._tilt_outside_frames = 0
        else:
            self._tilt_outside_frames = 0
            self._tilt_moving = False

        if not self._pan_moving and not self._tilt_moving:
            self.state = TrackerState.CENTERED
            self.last_reason = (
                "CENTERED: ball inside 30%x50% deadband — still"
                if cfg.enable_tilt_tracking
                else "CENTERED: ball inside 30% pan deadband (pan-only, tilt off) — still"
            )
            return None

        self.state = TrackerState.TRACKING
        if (now - self._last_move_ts) < cfg.step_interval_s:
            return None

        # Proportional correction, small smooth steps, ignore < 2 deg
        err_pan_deg = (dx / max(1.0, float(frame_w))) * cfg.fov_h_deg
        err_tilt_deg = -(dy / max(1.0, float(frame_h))) * cfg.fov_v_deg

        step_pan = (
            max(-cfg.max_step_deg, min(cfg.max_step_deg, err_pan_deg * cfg.kp_pan))
            if self._pan_moving
            else 0.0
        )
        step_tilt = (
            max(-cfg.max_step_deg, min(cfg.max_step_deg, err_tilt_deg * cfg.kp_tilt))
            if (cfg.enable_tilt_tracking and self._tilt_moving)
            else 0.0
        )

        if abs(step_pan) < cfg.min_move_deg:
            step_pan = 0.0
        if abs(step_tilt) < cfg.min_move_deg:
            step_tilt = 0.0

        # Skip an axis that is already at its angle limit so it doesn't block the other axis
        if step_pan != 0.0:
            lo_p, hi_p = cfg.pan_limits_deg
            if abs(max(lo_p, min(hi_p, self._pan_world + step_pan)) - self._pan_world) < cfg.min_move_deg:
                step_pan = 0.0
        if step_tilt != 0.0:
            lo_t, hi_t = cfg.tilt_limits_deg
            if abs(max(lo_t, min(hi_t, self._tilt_world + step_tilt)) - self._tilt_world) < cfg.min_move_deg:
                step_tilt = 0.0

        if step_pan == 0.0 and step_tilt == 0.0:
            self.last_reason = "TRACKING: correction < 2 deg or at limit — still"
            return None

        # Powerbank protection: move ONLY one servo at a time
        norm_x = abs(dx) / max(1.0, cx)
        norm_y = abs(dy) / max(1.0, cy)
        if step_pan != 0.0 and (step_tilt == 0.0 or norm_x >= norm_y):
            axis, delta = "pan", step_pan
        else:
            axis, delta = "tilt", step_tilt

        reason = (
            f"TRACKING: ball outside deadband -> {axis} {delta:+.1f}deg "
            f"(err_pan={err_pan_deg:+.1f}deg err_tilt={err_tilt_deg:+.1f}deg)"
        )
        return self._emit_step(axis=axis, world_delta_deg=delta, reason=reason, now=now)

    def snapshot(self) -> TrackerSnapshot:
        cfg = self.config
        return TrackerSnapshot(
            state=self.state,
            smoothed_pos=(round(self._sx, 1), round(self._sy, 1))
            if (self._sx is not None and self._sy is not None)
            else None,
            confirm_count=self._confirm_count,
            confirm_target=cfg.confirm_frames,
            pan_outside_frames=self._pan_outside_frames,
            tilt_outside_frames=self._tilt_outside_frames,
            pan_deg=round(self._pan_world, 1),
            tilt_deg=round(self._tilt_world, 1),
            deadband_w_fraction=cfg.deadband_width_fraction,
            deadband_h_fraction=cfg.deadband_height_fraction,
            deadband_inner_fraction=cfg.deadband_inner_fraction,
            last_reason=self.last_reason,
            last_command=self.last_command,
            enable_tilt_tracking=cfg.enable_tilt_tracking,
        )


_STATE_COLORS: dict[TrackerState, tuple[int, int, int]] = {
    TrackerState.IDLE: (170, 175, 185),      # gray
    TrackerState.CENTERED: (80, 235, 120),   # green
    TrackerState.TRACKING: (60, 200, 255),   # amber
}


def draw_tracker_overlay(
    frame: np.ndarray,
    snap: TrackerSnapshot,
    *,
    copy: bool = True,
    show_ball_marker: bool = True,
) -> np.ndarray:
    """Draw state (IDLE / CENTERED / TRACKING), deadband guides, and optional ball marker."""
    vis = frame.copy() if copy else frame
    h, w = vis.shape[:2]
    cx, cy = w // 2, h // 2

    db_hw = int(round(0.5 * snap.deadband_w_fraction * w))
    db_hh = int(round(0.5 * snap.deadband_h_fraction * h))
    in_hw = int(round(snap.deadband_inner_fraction * db_hw))
    in_hh = int(round(snap.deadband_inner_fraction * db_hh))

    if snap.enable_tilt_tracking:
        cv2.rectangle(vis, (cx - db_hw, cy - db_hh), (cx + db_hw, cy + db_hh), (75, 190, 120), 1, cv2.LINE_AA)
        cv2.rectangle(vis, (cx - in_hw, cy - in_hh), (cx + in_hw, cy + in_hh), (55, 130, 85), 1, cv2.LINE_AA)
        db_label = f"DEADBAND {int(round(snap.deadband_w_fraction * 100))}%x{int(round(snap.deadband_h_fraction * 100))}% (inner 80%)"
        label_y = cy - db_hh - 6
    else:
        # Pan-only mode: vertical deadband guides across full height (no auto-tilt)
        cv2.line(vis, (cx - db_hw, 0), (cx - db_hw, h), (75, 190, 120), 1, cv2.LINE_AA)
        cv2.line(vis, (cx + db_hw, 0), (cx + db_hw, h), (75, 190, 120), 1, cv2.LINE_AA)
        cv2.line(vis, (cx - in_hw, 0), (cx - in_hw, h), (55, 130, 85), 1, cv2.LINE_AA)
        cv2.line(vis, (cx + in_hw, 0), (cx + in_hw, h), (55, 130, 85), 1, cv2.LINE_AA)
        db_label = f"PAN-ONLY DEADBAND {int(round(snap.deadband_w_fraction * 100))}% (TILT LOCKED)"
        label_y = 22
    cv2.drawMarker(vis, (cx, cy), (75, 190, 120), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    cv2.putText(
        vis,
        db_label,
        (cx - db_hw + 6, max(18, label_y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (95, 210, 140),
        1,
        cv2.LINE_AA,
    )

    if show_ball_marker and snap.smoothed_pos is not None:
        bx, by = int(round(snap.smoothed_pos[0])), int(round(snap.smoothed_pos[1]))
        cv2.circle(vis, (bx, by), 7, (0, 235, 255), 2, cv2.LINE_AA)

    s_col = _STATE_COLORS.get(snap.state, (200, 200, 200))
    badge = (
        f"STATE: {snap.state.value} "
        f"(confirm={min(snap.confirm_count, snap.confirm_target)}/{snap.confirm_target}) "
        f"| Pan {snap.pan_deg:+.1f} Tilt {snap.tilt_deg:+.1f}"
    )
    cv2.rectangle(vis, (8, h - 56), (min(w - 8, 820), h - 8), (12, 16, 22), -1)
    cv2.rectangle(vis, (8, h - 56), (min(w - 8, 820), h - 8), s_col, 1)
    cv2.putText(vis, badge, (16, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, s_col, 2, cv2.LINE_AA)
    cv2.putText(
        vis,
        snap.last_reason[:102],
        (16, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (210, 218, 228),
        1,
        cv2.LINE_AA,
    )
    return vis
