"""Boundary-exit & margin-tracking pan-tilt trigger engine for Taurus."""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass
from typing import Any

from taurus.config import ProvisionalConfig, provisional_config

# Directional unit vectors (pan_sign: +right/-left, tilt_sign: +up/-down)
ZONE_VECTORS: dict[str, tuple[float, float]] = {
    "LEFT": (-1.0, 0.0),
    "RIGHT": (1.0, 0.0),
    "TOP": (0.0, 1.0),
    "BOTTOM": (0.0, -1.0),
    "TOP_LEFT": (-0.85, 0.85),
    "TOP_RIGHT": (0.85, 0.85),
    "BOTTOM_LEFT": (-0.85, -0.85),
    "BOTTOM_RIGHT": (0.85, -0.85),
    "CENTER": (0.0, 0.0),
}


def classify_boundary_zone(
    x: float,
    y: float,
    frame_w: int,
    frame_h: int,
    margin_x: float = 0.16,
    margin_y: float = 0.16,
    vx: float = 0.0,
    vy: float = 0.0,
    extrapolate_s: float = 0.0,
) -> str:
    """Classify where a ball is (or exited) relative to the inner safe boundary box."""
    px = x + vx * extrapolate_s
    py = y + vy * extrapolate_s

    left_x = frame_w * margin_x
    right_x = frame_w * (1.0 - margin_x)
    top_y = frame_h * margin_y
    bottom_y = frame_h * (1.0 - margin_y)

    horiz = ""
    if px <= left_x:
        horiz = "LEFT"
    elif px >= right_x:
        horiz = "RIGHT"

    vert = ""
    if py <= top_y:
        vert = "TOP"
    elif py >= bottom_y:
        vert = "BOTTOM"

    if vert and horiz:
        return f"{vert}_{horiz}"
    if vert:
        return vert
    if horiz:
        return horiz
    return "CENTER"


class AsyncPiServoSender:
    """Fire-and-forget low-latency UDP sender to pihost.local:7124 with live ack tracking."""

    def __init__(self, host: str = "pihost.local", port: int = 7124, enabled: bool = True) -> None:
        self.host = host
        self.port = port
        self.enabled = enabled
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(0.35)
        self._resolved_ip: str | None = None
        self._last_resolve_ts = 0.0
        self.last_ack: dict[str, Any] | None = None
        self.ack_ok = False
        self.tx_count = 0

    def _resolve(self) -> str | None:
        now = time.monotonic()
        if self._resolved_ip is not None and (now - self._last_resolve_ts) < 15.0:
            return self._resolved_ip
        try:
            self._resolved_ip = socket.gethostbyname(self.host)
            self._last_resolve_ts = now
        except OSError:
            self._resolved_ip = None
        return self._resolved_ip

    def send_sync(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        ip = self._resolve()
        if ip is None:
            return None
        wire = json.dumps(payload).encode("utf-8")
        with self._lock:
            self.tx_count += 1
            try:
                self._sock.sendto(wire, (ip, self.port))
                data, _ = self._sock.recvfrom(4096)
                ack = json.loads(data.decode("utf-8"))
                self.last_ack = ack
                self.ack_ok = bool(ack.get("ok"))
                return ack
            except (socket.timeout, OSError, ValueError):
                self.ack_ok = False
                return None

    def send_async(self, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        threading.Thread(target=self.send_sync, args=(payload,), daemon=True).start()

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


@dataclass
class TriggerDecision:
    """Structured boundary trigger emitted to logs, HUD, and Pi UDP servo receiver."""

    event: str
    zone: str
    target_id: str | None
    d_pan_deg: float
    d_tilt_deg: float
    last_pos: tuple[float, float] | None
    step_index: int = 0
    timestamp: float = 0.0


class BoundaryPanTiltController:
    """Converts locked-ball boundary crossings & frame exits into real-time Pi servo triggers."""

    def __init__(
        self,
        config: ProvisionalConfig | None = None,
        sender: AsyncPiServoSender | None = None,
        exit_only: bool = False,
        min_missing_frames: int | None = None,
    ) -> None:
        self.config = config or provisional_config()
        self.sender = sender
        self.exit_only = bool(exit_only)
        self.min_missing_frames = (
            int(min_missing_frames) if min_missing_frames is not None else (3 if self.exit_only else 2)
        )

        self.invert_pan = self.config.invert_pan
        self.invert_tilt = self.config.invert_tilt
        self.pan_step_deg = float(self.config.exit_pursuit_pan_step_deg)
        self.tilt_step_deg = float(self.config.exit_pursuit_tilt_step_deg)
        self.exit_max_steps = 2 if self.exit_only else int(self.config.exit_pursuit_max_steps)
        self.exit_interval_s = 0.75 if self.exit_only else float(self.config.exit_pursuit_interval_s)

        self._last_seen_pos: tuple[float, float] | None = None
        self._last_seen_vel: tuple[float, float] = (0.0, 0.0)
        self._last_seen_zone: str = "CENTER"
        self._last_target_id: str | None = None
        self._missing_frames: int = 0

        self._pursuit_zone: str | None = None
        self._pursuit_steps_sent: int = 0
        self._last_pursuit_ts: float = 0.0
        self._last_margin_ts: float = 0.0

        self.last_decision: TriggerDecision | None = None

    def reset(self) -> None:
        self._last_seen_pos = None
        self._last_seen_vel = (0.0, 0.0)
        self._last_seen_zone = "CENTER"
        self._last_target_id = None
        self._missing_frames = 0
        self._pursuit_zone = None
        self._pursuit_steps_sent = 0

    def _apply_polarity(self, d_pan: float, d_tilt: float) -> tuple[float, float]:
        if self.invert_pan:
            d_pan = -d_pan
        if self.invert_tilt:
            d_tilt = -d_tilt
        return round(d_pan, 2), round(d_tilt, 2)

    def _dispatch(self, decision: TriggerDecision) -> TriggerDecision:
        self.last_decision = decision
        if self.sender is not None:
            self.sender.send_async(
                {
                    "type": "boundary_trigger",
                    "event": decision.event,
                    "zone": decision.zone,
                    "target_id": decision.target_id,
                    "d_pan_deg": decision.d_pan_deg,
                    "d_tilt_deg": decision.d_tilt_deg,
                    "step": decision.step_index,
                    "t": decision.timestamp,
                }
            )
        return decision

    def update(
        self,
        *,
        locked_id: str | None,
        ball_pos: tuple[float, float] | None,
        ball_vel: tuple[float, float],
        frame_w: int,
        frame_h: int,
        now: float,
    ) -> TriggerDecision | None:
        """Process one frame for the currently locked ball entity and emit a trigger if needed."""
        cfg = self.config

        if locked_id is None:
            self.reset()
            return None

        # Ball is visible in the frame
        if ball_pos is not None:
            bx, by = ball_pos
            vx, vy = ball_vel
            self._last_seen_pos = (bx, by)
            self._last_seen_vel = (vx, vy)
            self._last_target_id = locked_id
            self._missing_frames = 0
            self._pursuit_zone = None
            self._pursuit_steps_sent = 0

            zone = classify_boundary_zone(
                bx,
                by,
                frame_w,
                frame_h,
                margin_x=cfg.boundary_margin_x,
                margin_y=cfg.boundary_margin_y,
            )
            self._last_seen_zone = zone

            # In exit_only mode, NEVER jitter or move servos while the locked ball is still inside the frame!
            if self.exit_only or zone == "CENTER":
                return None

            min_interval = 1.0 / max(1.0, cfg.servo_max_hz)
            if (now - self._last_margin_ts) < min_interval:
                return None
            self._last_margin_ts = now

            # Smooth proportional step scaled by how far past the boundary the ball is
            norm_x = (bx - frame_w / 2.0) / max(1.0, frame_w / 2.0)   # -1 left .. +1 right
            norm_y = -(by - frame_h / 2.0) / max(1.0, frame_h / 2.0)  # +1 top  .. -1 bottom

            d_pan = max(-cfg.max_step_deg, min(cfg.max_step_deg, norm_x * cfg.max_step_deg))
            d_tilt = (
                max(-cfg.max_step_deg, min(cfg.max_step_deg, norm_y * cfg.max_step_deg))
                if cfg.enable_tilt_tracking
                else 0.0
            )

            # Zero out axis that is still inside safe zone
            if "LEFT" not in zone and "RIGHT" not in zone:
                d_pan = 0.0
            if not cfg.enable_tilt_tracking or ("TOP" not in zone and "BOTTOM" not in zone):
                d_tilt = 0.0

            d_pan, d_tilt = self._apply_polarity(d_pan, d_tilt)
            if abs(d_pan) < 0.2 and abs(d_tilt) < 0.2:
                return None

            return self._dispatch(
                TriggerDecision(
                    event="ball_in_boundary_zone",
                    zone=zone,
                    target_id=locked_id,
                    d_pan_deg=d_pan,
                    d_tilt_deg=d_tilt,
                    last_pos=(round(bx, 1), round(by, 1)),
                    step_index=0,
                    timestamp=now,
                )
            )

        # Ball is temporarily missing — check if it exited a boundary side/corner!
        self._missing_frames += 1
        if self._last_seen_pos is None or self._missing_frames < self.min_missing_frames:
            return None

        if self._pursuit_zone is None:
            lx, ly = self._last_seen_pos
            vx, vy = self._last_seen_vel
            # Extrapolate forward along last velocity to identify exact exit side/corner
            exit_zone = classify_boundary_zone(
                lx,
                ly,
                frame_w,
                frame_h,
                margin_x=cfg.boundary_margin_x,
                margin_y=cfg.boundary_margin_y,
                vx=vx,
                vy=vy,
                extrapolate_s=0.22 if self.exit_only else 0.15,
            )
            if exit_zone == "CENTER" and self._last_seen_zone != "CENTER":
                exit_zone = self._last_seen_zone
            if exit_zone == "CENTER":
                # Fallback: only trigger if ball was genuinely near an edge (avoid false turn on mid-frame occlusion)
                rel_x = (lx / max(1.0, float(frame_w))) - 0.5
                rel_y = (ly / max(1.0, float(frame_h))) - 0.5
                edge_thresh = 0.24 if self.exit_only else 0.15
                h_side = "RIGHT" if rel_x > edge_thresh else ("LEFT" if rel_x < -edge_thresh else "")
                v_side = "BOTTOM" if rel_y > edge_thresh else ("TOP" if rel_y < -edge_thresh else "")
                if v_side and h_side:
                    exit_zone = f"{v_side}_{h_side}"
                elif v_side or h_side:
                    exit_zone = v_side or h_side

            if exit_zone == "CENTER":
                return None

            self._pursuit_zone = exit_zone
            self._pursuit_steps_sent = 0
            self._last_pursuit_ts = 0.0

        if self._pursuit_steps_sent >= self.exit_max_steps:
            return None

        if self._last_pursuit_ts > 0 and (now - self._last_pursuit_ts) < self.exit_interval_s:
            return None

        pan_dir, tilt_dir = ZONE_VECTORS.get(self._pursuit_zone, (0.0, 0.0))
        if not cfg.enable_tilt_tracking:
            tilt_dir = 0.0
            if pan_dir == 0.0:
                return None

        self._pursuit_steps_sent += 1
        self._last_pursuit_ts = now

        # Slightly taper follow-up pursuit steps so it doesn't overshoot wildly
        decay = 1.0 if self._pursuit_steps_sent == 1 else 0.70
        d_pan = pan_dir * self.pan_step_deg * decay
        d_tilt = tilt_dir * self.tilt_step_deg * decay
        d_pan, d_tilt = self._apply_polarity(d_pan, d_tilt)

        return self._dispatch(
            TriggerDecision(
                event="ball_exited_boundary",
                zone=self._pursuit_zone,
                target_id=self._last_target_id,
                d_pan_deg=d_pan,
                d_tilt_deg=d_tilt,
                last_pos=(round(self._last_seen_pos[0], 1), round(self._last_seen_pos[1], 1)),
                step_index=self._pursuit_steps_sent,
                timestamp=now,
            )
        )
