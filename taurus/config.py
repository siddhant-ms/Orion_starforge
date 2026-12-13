"""Provisional camera, yellow ball detector, boundary trigger, and gimbal configuration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class YellowDetectorConfig:
    """Tuned daylight / indoor Pi Cam 3 Wide yellow ball HSV + shape filter config (from project zip)."""

    pipeline_name: str = "daylight-yellow-hsv"
    # OpenCV HSV bounds (H: 0-179, S: 0-255, V: 0-255) — tuned for Pi Cam 3 Wide Sycc + daylight/LED
    hsv_lower: tuple[int, int, int] = (16, 75, 75)
    hsv_upper: tuple[int, int, int] = (40, 255, 255)

    blur_kernel: int = 5
    morph_kernel: int = 5

    # Area / radius limits (supports 3-inch yellow ball from ~0.2m to ~3.5m @ 1280x720)
    min_area_px: float = 120.0
    min_radius_px: float = 6.0
    max_radius_px: float = 340.0

    # Strict circular shape filters (accepts Pi Cam balls, rejects rects/ellipses/irregular polygons)
    min_circularity: float = 0.65
    min_solidity: float = 0.85
    min_extent: float = 0.65
    max_extent: float = 0.89
    min_fill_ratio: float = 0.66
    min_aspect_ratio: float = 0.70

    # Persistent entity tracker
    max_track_distance_px: float = 140.0
    track_ttl_s: float = 0.6


@dataclass
class ProvisionalConfig:
    """Central configuration for the Taurus vision, gesture lock, and pan-tilt pipeline."""

    yellow_detector: YellowDetectorConfig = field(default_factory=YellowDetectorConfig)

    # Target physical geometry (3-inch diameter yellow ball)
    ball_diameter_m: float = 0.0762
    ball_radius_m: float = 0.0381

    # Pi Camera Module 3 Wide stream defaults (matching cam_stream.py)
    frame_width: int = 1280
    frame_height: int = 720
    # Starting focal length at 640px width (scales linearly with width: 520px @ 1280x720)
    base_focal_px_at_640: float = 260.0
    focal_px_override: float | None = None

    # Pi edge node networking
    pi_host: str = "pihost.local"
    pi_stream_port: int = 7123
    pi_servo_port: int = 7124

    # Boundary-exit & margin-tracking gimbal triggers
    boundary_margin_x: float = 0.16   # outer 16% left/right triggers proactive pan
    boundary_margin_y: float = 0.16   # outer 16% top/bottom triggers proactive tilt
    pan_limits_deg: tuple[float, float] = (-90.0, 90.0)
    tilt_limits_deg: tuple[float, float] = (-90.0, 90.0)
    deadband_deg: float = 2.0
    kp_pan: float = 0.45
    kd_pan: float = 0.06
    kp_tilt: float = 0.45
    kd_tilt: float = 0.06
    max_step_deg: float = 8.0
    exit_pursuit_pan_step_deg: float = 14.0
    exit_pursuit_tilt_step_deg: float = 10.0
    exit_pursuit_max_steps: int = 3
    exit_pursuit_interval_s: float = 0.28
    servo_max_hz: float = 20.0
    enable_tilt_tracking: bool = False  # Pan-only by default; disable automatic dynamic tilt
    invert_pan: bool = True
    invert_tilt: bool = False

    # Depth clamping for outlier rejection
    min_depth_m: float = 0.12
    max_depth_m: float = 12.0

    def focal_px_for_width(self, width: int) -> float:
        """Return effective focal length in pixels for a given 16:9 frame width."""
        if self.focal_px_override is not None and self.focal_px_override > 0:
            return float(self.focal_px_override)
        return self.base_focal_px_at_640 * (float(width) / 640.0)


def provisional_config() -> ProvisionalConfig:
    """Factory returning a fresh ProvisionalConfig instance."""
    return ProvisionalConfig()
