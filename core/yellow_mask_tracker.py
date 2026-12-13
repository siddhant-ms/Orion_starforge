"""Ultra-low-latency neon-yellow spherical isolator & pan-only tracker (zero YOLO overhead).

Everything that is not a neon-yellow spherical target turns pure black (0, 0, 0),
leaving ONLY spherical neon-yellow balls highlighted on screen while smoothly driving
the pan-only servo toward the primary spherical target.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

_K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


@dataclass
class YellowMaskConfig:
    """Configuration for neon-yellow color isolation + balanced spherical filtering."""

    # Neon / optic-yellow HSV bounds (H: 21-44 catches vivid + greenish-neon yellow;
    # S >= 115, V >= 100 kills warm walls, skin, wood, shadows, and dull yellow clutter).
    hsv_lower: tuple[int, int, int] = (21, 115, 100)
    hsv_upper: tuple[int, int, int] = (44, 255, 255)

    # Balanced spherical checks ("a little spherical, not just a blob")
    min_area_px: float = 220.0
    max_area_ratio: float = 0.45
    min_radius_px: float = 9.0
    min_circularity: float = 0.60
    min_solidity: float = 0.80
    min_aspect_ratio: float = 0.65
    min_fill_ratio: float = 0.60

    max_objects: int = 6
    max_match_dist_px: float = 150.0
    track_ttl_s: float = 0.55


def estimate_ball_3d(
    cx: float,
    cy: float,
    radius_px: float,
    frame_w: int,
    frame_h: int,
    *,
    ball_diameter_m: float = 0.06,
    fov_h_deg: float = 102.0,
    pan_deg: float = 0.0,
    tilt_deg: float = 0.0,
) -> dict[str, float]:
    """Monocular pinhole 3D position & depth estimate for a sphere of known diameter (default 6 cm).

    Returns Three.js world coordinates (+X right, +Y up, -Z forward) rotated by current pan/tilt.
    """
    fw = max(1.0, float(frame_w))
    fh = max(1.0, float(frame_h))
    fx = (fw * 0.5) / max(1e-4, math.tan(math.radians(fov_h_deg * 0.5)))

    apparent_diam_px = max(2.0, 2.0 * float(radius_px))
    depth_m = (fx * float(ball_diameter_m)) / apparent_diam_px
    depth_m = max(0.10, min(6.0, depth_m))

    x_cam = ((float(cx) - fw * 0.5) / fx) * depth_m
    y_cam = -((float(cy) - fh * 0.5) / fx) * depth_m
    z_cam = -depth_m

    # Rotate camera-space point into world frame: tilt around +X, then pan around -Y (+pan = right)
    pitch = math.radians(float(tilt_deg))
    cp, sp = math.cos(pitch), math.sin(pitch)
    x1 = x_cam
    y1 = y_cam * cp - z_cam * sp
    z1 = y_cam * sp + z_cam * cp

    yaw = -math.radians(float(pan_deg))
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    x_w = x1 * cyaw + z1 * syaw
    y_w = y1
    z_w = -x1 * syaw + z1 * cyaw

    return {
        "x_m": round(x_w, 3),
        "y_m": round(y_w, 3),
        "z_m": round(z_w, 3),
        "depth_m": round(depth_m, 3),
        "x_cam": round(x_cam, 3),
        "y_cam": round(y_cam, 3),
        "z_cam": round(z_cam, 3),
    }


def isolate_yellow_frame(
    frame_bgr: np.ndarray,
    hsv_lower: tuple[int, int, int] = (21, 115, 100),
    hsv_upper: tuple[int, int, int] = (44, 255, 255),
) -> tuple[np.ndarray, np.ndarray]:
    """Return (yellow_only_bgr, binary_mask) for neon-yellow shades on a pure black background."""
    # Skip GaussianBlur (open/close morphology already suppresses noise in <1ms total!)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K_OPEN, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K_CLOSE, iterations=1)

    isolated = cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask)
    return isolated, mask


class YellowMaskDetector:
    """Zero-lag neon-yellow spherical isolator + centroid tracker for pan-only servo following."""

    def __init__(self, config: YellowMaskConfig | None = None) -> None:
        self.config = config or YellowMaskConfig()
        self.hsv_lower: tuple[int, int, int] = tuple(int(v) for v in self.config.hsv_lower)
        self.hsv_upper: tuple[int, int, int] = tuple(int(v) for v in self.config.hsv_upper)
        self.min_area_px: float = float(self.config.min_area_px)
        self.min_circularity: float = float(self.config.min_circularity)
        self.min_solidity: float = float(self.config.min_solidity)
        self.min_aspect_ratio: float = float(self.config.min_aspect_ratio)
        self.min_fill_ratio: float = float(self.config.min_fill_ratio)
        self.min_radius_px: float = float(self.config.min_radius_px)
        self.confirm_frames: int = 1

        self._tracks: dict[str, dict[str, Any]] = {}
        self._next_num: int = 1

    def reset_tracks(self) -> None:
        self._tracks.clear()
        self._next_num = 1

    def close(self) -> None:
        return None

    def detect_and_isolate(
        self,
        frame: np.ndarray | None,
        timestamp_seconds: float = 0.0,
    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
        """Return (tracked_spheres, isolated_sphere_yellow_bgr, sphere_binary_mask).

        Non-spherical yellow blobs are masked out to pure black so ONLY spherical
        neon-yellow targets glow on screen and drive pan tracking.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            empty_bgr = np.zeros((1, 1, 3), dtype=np.uint8)
            empty_mask = np.zeros((1, 1), dtype=np.uint8)
            return [], empty_bgr, empty_mask

        fh, fw = frame.shape[:2]
        ts = float(timestamp_seconds) if timestamp_seconds > 0 else time.monotonic()

        _, raw_mask = isolate_yellow_frame(frame, self.hsv_lower, self.hsv_upper)
        contours, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = float(fh * fw) * self.config.max_area_ratio

        sphere_mask = np.zeros((fh, fw), dtype=np.uint8)
        raw: list[dict[str, Any]] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self.min_area_px or area > max_area:
                continue

            perimeter = float(cv2.arcLength(cnt, True))
            if perimeter <= 1e-5:
                continue
            circularity = min(1.0, (4.0 * math.pi * area) / (perimeter * perimeter))
            if circularity < self.min_circularity:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            if hull_area <= 1e-6:
                continue
            solidity = area / hull_area
            if solidity < self.min_solidity:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 8 or bh < 8:
                continue
            aspect_ratio = min(bw, bh) / float(max(bw, bh))
            if aspect_ratio < self.min_aspect_ratio:
                continue

            (enc_x, enc_y), enc_r = cv2.minEnclosingCircle(cnt)
            radius = float(enc_r)
            if radius < self.min_radius_px:
                continue

            fill_ratio = min(1.0, area / max(math.pi * radius * radius, 1e-6))
            if fill_ratio < self.min_fill_ratio:
                continue

            # Passed spherical check -> include this target in the glowing yellow-on-black view
            cv2.drawContours(sphere_mask, [cnt], -1, 255, -1)

            moments = cv2.moments(cnt)
            if moments["m00"] > 1e-6:
                cx = float(moments["m10"] / moments["m00"])
                cy = float(moments["m01"] / moments["m00"])
            else:
                cx, cy = float(enc_x), float(enc_y)

            score = area * (circularity ** 2) * solidity * fill_ratio
            confidence = min(1.0, (circularity + solidity + fill_ratio) / 3.0)
            raw.append(
                {
                    "color": "YELLOW",
                    "x": cx,
                    "y": cy,
                    "r": radius,
                    "bbox": [int(bx), int(by), int(bw), int(bh)],
                    "area": area,
                    "circularity": round(circularity, 3),
                    "solidity": round(solidity, 3),
                    "fill_ratio": round(fill_ratio, 3),
                    "score": score,
                    "confidence": round(confidence, 3),
                }
            )

        # Intersect with raw_mask so interior holes/glare look natural while non-sphere blobs stay black
        final_mask = cv2.bitwise_and(raw_mask, sphere_mask)
        isolated = cv2.bitwise_and(frame, frame, mask=final_mask)

        raw.sort(key=lambda d: d["score"], reverse=True)
        tracked = self._update_tracks(raw[: self.config.max_objects], ts, frame_w=fw)
        return tracked, isolated, final_mask

    def detect(
        self,
        frame: np.ndarray | None,
        timestamp_seconds: float = 0.0,
        *,
        return_mask: bool = False,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], np.ndarray]:
        tracked, _, mask = self.detect_and_isolate(frame, timestamp_seconds)
        return (tracked, mask) if return_mask else tracked

    def _update_tracks(
        self,
        candidates: list[dict[str, Any]],
        ts: float,
        *,
        frame_w: int,
    ) -> list[dict[str, Any]]:
        scale = max(1.0, frame_w / 640.0)
        max_dist = self.config.max_match_dist_px * scale

        unmatched = set(self._tracks.keys())
        active: list[dict[str, Any]] = []

        for det in candidates:
            best_tid = None
            best_dist = max_dist
            for tid in unmatched:
                tr = self._tracks[tid]
                d = math.hypot(tr["x"] - det["x"], tr["y"] - det["y"])
                if d < best_dist:
                    best_dist = d
                    best_tid = tid

            if best_tid is not None:
                unmatched.remove(best_tid)
                tr = self._tracks[best_tid]
                tr["x"] = 0.80 * det["x"] + 0.20 * tr["x"]
                tr["y"] = 0.80 * det["y"] + 0.20 * tr["y"]
                tr["r"] = 0.75 * det["r"] + 0.25 * tr["r"]
                tr["bbox"] = det["bbox"]
                tr["area"] = det["area"]
                tr["circularity"] = det["circularity"]
                tr["confidence"] = det["confidence"]
                tr["last_seen"] = ts
                tr["coasting"] = False
                tid = best_tid
            else:
                tid = f"YELLOW_{self._next_num}"
                self._next_num += 1
                self._tracks[tid] = {
                    "id": tid,
                    "color": "YELLOW",
                    "x": det["x"],
                    "y": det["y"],
                    "r": det["r"],
                    "bbox": det["bbox"],
                    "vx": 0.0,
                    "vy": 0.0,
                    "area": det["area"],
                    "circularity": det["circularity"],
                    "confidence": det["confidence"],
                    "last_seen": ts,
                    "coasting": False,
                }

            active.append(dict(self._tracks[tid]))

        for tid in unmatched:
            if (ts - self._tracks[tid]["last_seen"]) > self.config.track_ttl_s:
                del self._tracks[tid]

        active.sort(key=lambda t: (t["confidence"], t["area"]), reverse=True)
        return active
