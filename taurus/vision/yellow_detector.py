"""Fast, reference-inspired HSV + shape yellow ball detector with persistent entity IDs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from taurus.config import ProvisionalConfig, YellowDetectorConfig, provisional_config

# Reference yellow ball HSV bounds (OpenCV H: 0-179, S: 0-255, V: 0-255).
# Matches reference (16, 75, 75)-(38, 255, 255) with S_min=78 to reject muted beige/skin tones.
YELLOW_HSV_LOWER: tuple[int, int, int] = (16, 78, 75)
YELLOW_HSV_UPPER: tuple[int, int, int] = (38, 255, 255)
BALL_COLOR_RANGES: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
    "YELLOW": [
        (
            np.array(YELLOW_HSV_LOWER, dtype=np.uint8),
            np.array(YELLOW_HSV_UPPER, dtype=np.uint8),
        )
    ]
}


def build_yellow_mask(
    frame: np.ndarray,
    hsv_lower: tuple[int, int, int] = YELLOW_HSV_LOWER,
    hsv_upper: tuple[int, int, int] = YELLOW_HSV_UPPER,
    *,
    morph_kernel: np.ndarray | None = None,
    blur_kernel: int = 0,
) -> np.ndarray:
    """Segment yellow regions using direct HSV thresholding + single-pass open/close morphology."""
    src = frame
    if blur_kernel >= 3:
        k = int(blur_kernel) | 1
        src = cv2.GaussianBlur(frame, (k, k), 0)

    hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    kernel = (
        morph_kernel
        if morph_kernel is not None
        else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def detect_raw_yellow_balls(
    mask: np.ndarray,
    *,
    min_area_px: float = 180.0,
    min_radius_px: float = 8.0,
    max_radius_px: float = 340.0,
    min_circularity: float = 0.55,
    min_solidity: float = 0.72,
    min_extent: float = 0.50,
    max_extent: float = 0.90,
    min_fill_ratio: float = 0.50,
    min_aspect_ratio: float = 0.55,
    min_poly_vertices: int = 6,
    relaxed: bool = False,
) -> list[dict]:
    """Extract circular yellow ball candidates from a binary mask.

    Uses the reference contour pipeline (RETR_EXTERNAL, circularity >= 0.55,
    minEnclosingCircle radius >= 8) plus ball-friendly anti-clutter guards that
    reject flat polygons/rectangles/sticky-notes while keeping real yellow balls
    under glare, shadows, finger overlap, and motion blur.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Relaxed mode is used by RealtimeYellowBallDetector to allow already-locked tracks
    # to survive brief glare/shadow/motion-blur frames without dropping or flickering.
    gate_area = max(90.0, min_area_px * 0.65) if relaxed else min_area_px
    gate_radius = max(5.0, min_radius_px - 2.0) if relaxed else min_radius_px
    gate_circ = max(0.42, min_circularity - 0.10) if relaxed else min_circularity
    gate_sol = max(0.62, min_solidity - 0.10) if relaxed else min_solidity
    gate_min_ext = max(0.38, min_extent - 0.10) if relaxed else min_extent
    gate_max_ext = min(0.94, max_extent + 0.03) if relaxed else max_extent
    gate_asp = max(0.45, min_aspect_ratio - 0.10) if relaxed else min_aspect_ratio
    gate_fill = max(0.40, min_fill_ratio - 0.10) if relaxed else min_fill_ratio

    candidates: list[dict] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < gate_area:
            continue

        perimeter = float(cv2.arcLength(cnt, True))
        if perimeter <= 1e-6:
            continue

        circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
        if circularity < gate_circ:
            continue

        (enc_x, enc_y), enc_radius = cv2.minEnclosingCircle(cnt)
        enc_r = float(enc_radius)
        if enc_r < gate_radius or enc_r > max_radius_px:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 1e-6:
            continue
        solidity = area / hull_area
        if solidity < gate_sol:
            continue

        _, _, bw, bh = cv2.boundingRect(cnt)
        bbox_area = float(bw * bh)
        if bbox_area <= 1e-6:
            continue
        extent = area / bbox_area
        if extent < gate_min_ext or extent > gate_max_ext:
            continue

        aspect_ratio = float(min(bw, bh)) / float(max(bw, bh))
        if aspect_ratio < gate_asp:
            continue

        circle_area = math.pi * enc_r * enc_r
        fill_ratio = area / max(circle_area, 1e-6)
        if fill_ratio < gate_fill:
            continue

        # Reject sharp-cornered polygons (rectangles, sticky notes, pentagons) once the
        # contour is large enough for polygon approximation to be reliable (r >= 12 px).
        poly_verts = len(cv2.approxPolyDP(cnt, 0.03 * perimeter, True))
        passes_poly = (enc_r < 12.0) or (poly_verts >= min_poly_vertices)
        if not relaxed and not passes_poly:
            continue

        # Use minEnclosingCircle center/radius (handles bottom shadows & edge glare well);
        # lightly blend with moments centroid when the contour is symmetric for sub-pixel smoothness.
        cx, cy = float(enc_x), float(enc_y)
        moments = cv2.moments(cnt)
        if moments["m00"] > 1e-6 and fill_ratio >= 0.78:
            mx = float(moments["m10"] / moments["m00"])
            my = float(moments["m01"] / moments["m00"])
            cx = 0.5 * cx + 0.5 * mx
            cy = 0.5 * cy + 0.5 * my

        passes_strict = (
            area >= min_area_px
            and enc_r >= min_radius_px
            and circularity >= min_circularity
            and solidity >= min_solidity
            and min_extent <= extent <= max_extent
            and aspect_ratio >= min_aspect_ratio
            and fill_ratio >= min_fill_ratio
            and passes_poly
        )
        confidence = min(1.0, (min(circularity, 1.0) + solidity + min(fill_ratio, 1.0)) / 3.0)

        candidates.append(
            {
                "color": "YELLOW",
                "x": cx,
                "y": cy,
                "r": enc_r,
                "area": area,
                "circularity": circularity,
                "solidity": solidity,
                "extent": extent,
                "fill_ratio": fill_ratio,
                "confidence": confidence,
                "strict": passes_strict,
            }
        )

    candidates.sort(key=lambda item: (item["strict"], item["r"], item["confidence"]), reverse=True)
    return candidates


@dataclass
class BallDetection:
    """Single detected yellow ball entity in image pixel coordinates."""

    id: int
    center_x: float
    center_y: float
    radius: float
    circularity: float
    solidity: float
    extent: float
    pipeline: str
    timestamp_seconds: float
    area: float = 0.0
    fill_ratio: float = 0.0
    confidence: float = 1.0
    entity_id: str = ""

    def __post_init__(self) -> None:
        if not self.entity_id:
            self.entity_id = f"BALL_{self.id}_YELLOW"


@dataclass
class _Track:
    track_id: int
    cx: float
    cy: float
    vx: float
    vy: float
    radius: float
    last_seen: float


class YellowBallDetector:
    """Detects circular yellow balls in uint8 BGR frames and assigns stable entity IDs."""

    def __init__(self, config: YellowDetectorConfig | ProvisionalConfig | None = None) -> None:
        if config is None:
            self.config = provisional_config().yellow_detector
        elif isinstance(config, ProvisionalConfig):
            self.config = config.yellow_detector
        else:
            self.config = config

        self._next_id = 1
        self._tracks: dict[int, _Track] = {}
        k = max(3, int(self.config.morph_kernel) | 1)
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    @staticmethod
    def _is_valid_bgr_image(frame: object) -> bool:
        if frame is None or not isinstance(frame, np.ndarray):
            return False
        if frame.ndim != 3 or frame.shape[2] != 3:
            return False
        if frame.shape[0] == 0 or frame.shape[1] == 0:
            return False
        if frame.dtype != np.uint8:
            return False
        return True

    def detect(self, frame: np.ndarray | None, timestamp_seconds: float = 0.0) -> list[BallDetection]:
        """Detect circular yellow balls in a uint8 BGR frame and maintain persistent IDs."""
        if not self._is_valid_bgr_image(frame):
            return []

        cfg = self.config
        mask = build_yellow_mask(
            frame,
            cfg.hsv_lower,
            cfg.hsv_upper,
            morph_kernel=self._morph_kernel,
            blur_kernel=cfg.blur_kernel,
        )
        candidates = detect_raw_yellow_balls(
            mask,
            min_area_px=cfg.min_area_px,
            min_radius_px=cfg.min_radius_px,
            max_radius_px=cfg.max_radius_px,
            min_circularity=cfg.min_circularity,
            min_solidity=cfg.min_solidity,
            min_extent=cfg.min_extent,
            max_extent=cfg.max_extent,
            min_fill_ratio=cfg.min_fill_ratio,
            min_aspect_ratio=cfg.min_aspect_ratio,
            relaxed=False,
        )
        return self._assign_track_ids(candidates, float(timestamp_seconds), frame_w=frame.shape[1])

    def _assign_track_ids(
        self,
        candidates: list[dict],
        ts: float,
        *,
        frame_w: int = 640,
    ) -> list[BallDetection]:
        cfg = self.config
        stale_ids = [
            tid for tid, trk in self._tracks.items() if (ts - trk.last_seen) > cfg.track_ttl_s
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        scale = max(1.0, float(frame_w) / 640.0)
        max_dist = cfg.max_track_distance_px * scale

        used_tracks: set[int] = set()
        detections: list[BallDetection] = []

        for cand in candidates:
            cx = cand["x"]
            cy = cand["y"]
            radius = cand["r"]

            best_id: int | None = None
            best_dist = max_dist

            for tid, trk in self._tracks.items():
                if tid in used_tracks:
                    continue
                dist = math.hypot(cx - trk.cx, cy - trk.cy)
                if dist < best_dist:
                    best_dist = dist
                    best_id = tid

            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
                self._tracks[best_id] = _Track(best_id, cx, cy, 0.0, 0.0, radius, ts)
            else:
                trk = self._tracks[best_id]
                dt = max(1e-3, ts - trk.last_seen) if ts > trk.last_seen else 0.04
                vx = (cx - trk.cx) / dt
                vy = (cy - trk.cy) / dt
                trk.vx = 0.6 * vx + 0.4 * trk.vx
                trk.vy = 0.6 * vy + 0.4 * trk.vy
                trk.cx = 0.82 * cx + 0.18 * trk.cx
                trk.cy = 0.82 * cy + 0.18 * trk.cy
                trk.radius = 0.72 * radius + 0.28 * trk.radius
                trk.last_seen = ts
                cx, cy, radius = trk.cx, trk.cy, trk.radius

            used_tracks.add(best_id)
            detections.append(
                BallDetection(
                    id=best_id,
                    center_x=cx,
                    center_y=cy,
                    radius=radius,
                    circularity=cand["circularity"],
                    solidity=cand["solidity"],
                    extent=cand["extent"],
                    pipeline=cfg.pipeline_name,
                    timestamp_seconds=ts,
                    area=cand["area"],
                    fill_ratio=cand["fill_ratio"],
                    confidence=cand["confidence"],
                )
            )

        return detections

    def get_track_velocity(self, track_id: int) -> tuple[float, float]:
        """Return smoothed (vx, vy) in pixels/sec for a tracked entity."""
        trk = self._tracks.get(track_id)
        if trk is None:
            return (0.0, 0.0)
        return (trk.vx, trk.vy)


class RealtimeYellowBallDetector:
    """Responsive, anti-flicker yellow ball detector with CentroidBallTracker-style matching.

    - Uses the reference direct HSV + single-pass open/close + circularity >= 0.55 pipeline
      with ball-friendly anti-clutter guards so real yellow balls are detected reliably even
      under specular glare, shadows, or motion blur while flat clutter is rejected.
    - Resilient multi-frame confirmation (1-frame grace period so a brief lighting flicker
      does not wipe pending confirmation) + short coast hold so confirmed locks stay steady.
    """

    def __init__(
        self,
        hsv_lower: tuple[int, int, int] = YELLOW_HSV_LOWER,
        hsv_upper: tuple[int, int, int] = YELLOW_HSV_UPPER,
        min_area_px: float = 180.0,
        min_circularity: float = 0.55,
        min_solidity: float = 0.72,
        min_extent: float = 0.50,
        max_extent: float = 0.90,
        min_fill_ratio: float = 0.50,
        min_aspect_ratio: float = 0.55,
        min_radius_px: float = 8.0,
        max_radius_px: float = 340.0,
        max_match_dist_px: float = 115.0,
        confirm_frames: int = 3,
        max_coast_frames: int = 6,
        track_ttl_s: float = 0.55,
    ) -> None:
        self.hsv_lower = tuple(int(v) for v in hsv_lower)
        self.hsv_upper = tuple(int(v) for v in hsv_upper)
        self.min_area_px = float(min_area_px)
        self.min_circularity = float(min_circularity)
        self.min_solidity = float(min_solidity)
        self.min_extent = float(min_extent)
        self.max_extent = float(max_extent)
        self.min_fill_ratio = float(min_fill_ratio)
        self.min_aspect_ratio = float(min_aspect_ratio)
        self.min_radius_px = float(min_radius_px)
        self.max_radius_px = float(max_radius_px)
        self.max_match_dist_px = float(max_match_dist_px)
        self.confirm_frames = max(1, int(confirm_frames))
        self.max_coast_frames = max(0, int(max_coast_frames))
        self.track_ttl_s = float(track_ttl_s)

        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._tracks: dict[str, dict] = {}
        self._pending: list[dict] = []
        self._next_num = 1

    def reset_tracks(self) -> None:
        self._tracks.clear()
        self._pending.clear()
        self._next_num = 1

    def detect(
        self,
        frame: np.ndarray | None,
        timestamp_seconds: float = 0.0,
        *,
        return_mask: bool = False,
    ) -> list[dict] | tuple[list[dict], np.ndarray]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            empty_mask = np.zeros((1, 1), dtype=np.uint8)
            return ([], empty_mask) if return_mask else []

        h, w = frame.shape[:2]
        mask = build_yellow_mask(
            frame,
            self.hsv_lower,
            self.hsv_upper,
            morph_kernel=self._kernel,
            blur_kernel=0,
        )
        candidates = detect_raw_yellow_balls(
            mask,
            min_area_px=self.min_area_px,
            min_radius_px=self.min_radius_px,
            max_radius_px=self.max_radius_px,
            min_circularity=self.min_circularity,
            min_solidity=self.min_solidity,
            min_extent=self.min_extent,
            max_extent=self.max_extent,
            min_fill_ratio=self.min_fill_ratio,
            min_aspect_ratio=self.min_aspect_ratio,
            relaxed=True,
        )
        for cand in candidates:
            cand["circularity"] = round(cand["circularity"], 3)
            cand["solidity"] = round(cand["solidity"], 3)
            cand["fill_ratio"] = round(cand["fill_ratio"], 3)
            cand["confidence"] = round(cand["confidence"], 3)

        tracked = self._update_tracks(candidates, float(timestamp_seconds), frame_w=w, frame_h=h)
        return (tracked, mask) if return_mask else tracked

    def _update_tracks(
        self,
        candidates: list[dict],
        ts: float,
        frame_w: int,
        frame_h: int,
    ) -> list[dict]:
        scale = max(1.0, frame_w / 640.0)
        max_dist = self.max_match_dist_px * scale

        # 1. Match candidates to ALREADY-CONFIRMED tracks first (allows relaxed hysteresis)
        unmatched_tracks = set(self._tracks.keys())
        used_cands: set[int] = set()

        for ci, det in enumerate(candidates):
            best_tid = None
            best_dist = max_dist
            for tid in unmatched_tracks:
                tr = self._tracks[tid]
                dt = max(0.0, min(0.25, ts - tr["last_seen"]))
                pred_x = tr["x"] + tr["vx"] * dt * 0.5
                pred_y = tr["y"] + tr["vy"] * dt * 0.5
                d = math.hypot(pred_x - det["x"], pred_y - det["y"])
                if d < best_dist:
                    best_dist = d
                    best_tid = tid

            if best_tid is not None:
                unmatched_tracks.remove(best_tid)
                used_cands.add(ci)
                tr = self._tracks[best_tid]
                dt = max(1e-3, ts - tr["last_seen"]) if ts > tr["last_seen"] else 0.04
                vx = (det["x"] - tr["x"]) / dt
                vy = (det["y"] - tr["y"]) / dt
                tr["vx"] = 0.55 * vx + 0.45 * tr["vx"]
                tr["vy"] = 0.55 * vy + 0.45 * tr["vy"]
                tr["x"] = 0.78 * det["x"] + 0.22 * tr["x"]
                tr["y"] = 0.78 * det["y"] + 0.22 * tr["y"]
                tr["r"] = 0.72 * det["r"] + 0.28 * tr["r"]
                tr["circularity"] = det["circularity"]
                tr["area"] = det["area"]
                tr["confidence"] = det["confidence"]
                tr["last_seen"] = ts
                tr["missed"] = 0
                tr["coasting"] = False

        # 2. Coast briefly on unmatched confirmed tracks to prevent brief flicker drops
        expired: list[str] = []
        for tid in unmatched_tracks:
            tr = self._tracks[tid]
            tr["missed"] += 1
            age = ts - tr["last_seen"]
            if tr["missed"] > self.max_coast_frames or age > self.track_ttl_s:
                expired.append(tid)
            else:
                tr["coasting"] = True
                tr["x"] = max(0.0, min(float(frame_w - 1), tr["x"] + tr["vx"] * 0.02))
                tr["y"] = max(0.0, min(float(frame_h - 1), tr["y"] + tr["vy"] * 0.02))
                tr["vx"] *= 0.85
                tr["vy"] *= 0.85
        for tid in expired:
            del self._tracks[tid]

        # 3. Only STRICT candidates can enter / advance the pending confirmation buffer.
        # Keep unmatched pending entries for 1 grace frame so a single glare flicker does not wipe progress.
        used_pending: set[int] = set()
        next_pending: list[dict] = []
        for ci, det in enumerate(candidates):
            if ci in used_cands or not det["strict"]:
                continue

            matched_pi = None
            best_pd = max_dist * 0.75
            for pi, p in enumerate(self._pending):
                if pi in used_pending:
                    continue
                d = math.hypot(p["x"] - det["x"], p["y"] - det["y"])
                if d < best_pd:
                    best_pd = d
                    matched_pi = pi

            if matched_pi is not None:
                used_pending.add(matched_pi)
                hits = self._pending[matched_pi]["hits"] + 1
            else:
                hits = 1

            if hits >= self.confirm_frames:
                tid = f"BALL_{self._next_num}_YELLOW"
                self._next_num += 1
                self._tracks[tid] = {
                    "id": tid,
                    "color": "YELLOW",
                    "x": det["x"],
                    "y": det["y"],
                    "r": det["r"],
                    "vx": 0.0,
                    "vy": 0.0,
                    "circularity": det["circularity"],
                    "area": det["area"],
                    "confidence": det["confidence"],
                    "last_seen": ts,
                    "missed": 0,
                    "coasting": False,
                }
            else:
                next_pending.append(
                    {"x": det["x"], "y": det["y"], "hits": hits, "missed": 0, "last_seen": ts}
                )

        for pi, p in enumerate(self._pending):
            if pi in used_pending:
                continue
            missed = p.get("missed", 0) + 1
            if missed <= 1 and (ts - p["last_seen"]) <= 0.18:
                next_pending.append({**p, "missed": missed})

        self._pending = next_pending

        # Return confirmed tracks sorted by size (largest / closest first)
        confirmed = [dict(tr) for tr in self._tracks.values()]
        confirmed.sort(key=lambda t: t["r"], reverse=True)
        return confirmed
