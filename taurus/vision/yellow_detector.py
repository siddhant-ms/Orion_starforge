"""Strict daylight/Pi-Cam HSV + shape yellow ball detector copied from taurus_starforge_project.zip."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from taurus.config import ProvisionalConfig, YellowDetectorConfig, provisional_config

# Exact Pi Cam 3 Wide tuned HSV bounds from E:\taurus_starforge_project.zip
YELLOW_HSV_LOWER: tuple[int, int, int] = (16, 75, 75)
YELLOW_HSV_UPPER: tuple[int, int, int] = (40, 255, 255)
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
    blur_kernel: int = 5,
) -> np.ndarray:
    """Exact zip pipeline: GaussianBlur(5x5) -> BGR2HSV -> inRange -> MORPH_OPEN(1x) -> MORPH_CLOSE(2x)."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        return np.zeros((1, 1), dtype=np.uint8)
    if frame.shape[0] == 0 or frame.shape[1] == 0 or frame.dtype != np.uint8:
        return np.zeros(frame.shape[:2], dtype=np.uint8)

    blur_k = max(3, int(blur_kernel) | 1)
    blurred = cv2.GaussianBlur(frame, (blur_k, blur_k), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    kernel = (
        morph_kernel
        if morph_kernel is not None
        else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def detect_raw_yellow_balls(
    mask: np.ndarray,
    *,
    min_area_px: float = 120.0,
    min_radius_px: float = 6.0,
    max_radius_px: float = 340.0,
    min_circularity: float = 0.65,
    min_solidity: float = 0.85,
    min_extent: float = 0.65,
    max_extent: float = 0.89,
    min_fill_ratio: float = 0.66,
    min_aspect_ratio: float = 0.70,
    max_balls: int = 10,
    relaxed: bool = False,
) -> list[dict]:
    """Exact contour + spherical shape filtering from E:\\taurus_starforge_project.zip."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[dict] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px:
            continue

        perimeter = float(cv2.arcLength(cnt, True))
        if perimeter <= 1e-6:
            continue

        circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
        if circularity < min_circularity:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 1e-6:
            continue
        solidity = area / hull_area
        if solidity < min_solidity:
            continue

        bx, by, bw, bh = cv2.boundingRect(cnt)
        bbox_area = float(bw * bh)
        if bbox_area <= 1e-6:
            continue
        extent = area / bbox_area
        if extent < min_extent or extent > max_extent:
            continue

        aspect_ratio = float(min(bw, bh)) / float(max(bw, bh))
        if aspect_ratio < min_aspect_ratio:
            continue

        (cx, cy), enc_radius = cv2.minEnclosingCircle(cnt)
        if enc_radius < min_radius_px or enc_radius > max_radius_px:
            continue

        circle_area = math.pi * float(enc_radius) * float(enc_radius)
        fill_ratio = area / max(circle_area, 1e-6)
        if fill_ratio < min_fill_ratio:
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] > 1e-6:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])

        equiv_r = math.sqrt(area / math.pi)
        refined_r = 0.5 * float(enc_radius) + 0.5 * equiv_r
        confidence = min(1.0, (min(circularity, 1.0) + solidity + min(fill_ratio, 1.0)) / 3.0)

        candidates.append(
            {
                "color": "YELLOW",
                "x": float(cx),
                "y": float(cy),
                "r": refined_r,
                "bbox": [int(bx), int(by), int(bw), int(bh)],
                "area": area,
                "circularity": circularity,
                "solidity": solidity,
                "extent": extent,
                "fill_ratio": fill_ratio,
                "confidence": confidence,
                "strict": True,
            }
        )

    candidates.sort(key=lambda item: item["r"], reverse=True)
    return candidates[:max_balls]


def detect_yellow_spheres(
    frame_bgr: np.ndarray,
    *,
    hsv_lower: tuple[int, int, int] = YELLOW_HSV_LOWER,
    hsv_upper: tuple[int, int, int] = YELLOW_HSV_UPPER,
    blur_kernel: int = 5,
    morph_kernel: np.ndarray | None = None,
    min_area_px: float = 120.0,
    min_radius_px: float = 6.0,
    max_radius_px: float = 340.0,
    min_circularity: float = 0.65,
    min_solidity: float = 0.85,
    min_extent: float = 0.65,
    max_extent: float = 0.89,
    min_fill_ratio: float = 0.66,
    min_aspect_ratio: float = 0.70,
    max_balls: int = 10,
    **_: object,
) -> tuple[list[dict], np.ndarray]:
    """Run the exact zip yellow ball detection pipeline and return (candidates, mask)."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray):
        return [], np.zeros((1, 1), dtype=np.uint8)
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        return [], np.zeros((1, 1), dtype=np.uint8)
    if frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
        return [], np.zeros(frame_bgr.shape[:2], dtype=np.uint8)

    mask = build_yellow_mask(
        frame_bgr,
        hsv_lower,
        hsv_upper,
        morph_kernel=morph_kernel,
        blur_kernel=blur_kernel,
    )
    candidates = detect_raw_yellow_balls(
        mask,
        min_area_px=min_area_px,
        min_radius_px=min_radius_px,
        max_radius_px=max_radius_px,
        min_circularity=min_circularity,
        min_solidity=min_solidity,
        min_extent=min_extent,
        max_extent=max_extent,
        min_fill_ratio=min_fill_ratio,
        min_aspect_ratio=min_aspect_ratio,
        max_balls=max_balls,
    )
    return candidates, mask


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
    bbox_x: int = 0
    bbox_y: int = 0
    bbox_w: int = 0
    bbox_h: int = 0
    entity_id: str = ""

    def __post_init__(self) -> None:
        if not self.entity_id:
            self.entity_id = f"BALL_{self.id}_YELLOW"
        if self.bbox_w <= 0 or self.bbox_h <= 0:
            r = max(1, int(round(self.radius)))
            self.bbox_x = int(round(self.center_x)) - r
            self.bbox_y = int(round(self.center_y)) - r
            self.bbox_w = 2 * r
            self.bbox_h = 2 * r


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
    """Exact YellowBallDetector from E:\\taurus_starforge_project.zip with bounding boxes & IDs."""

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
        candidates, _ = detect_yellow_spheres(
            frame,
            hsv_lower=cfg.hsv_lower,
            hsv_upper=cfg.hsv_upper,
            blur_kernel=cfg.blur_kernel,
            morph_kernel=self._morph_kernel,
            min_area_px=cfg.min_area_px,
            min_radius_px=cfg.min_radius_px,
            max_radius_px=cfg.max_radius_px,
            min_circularity=cfg.min_circularity,
            min_solidity=cfg.min_solidity,
            min_extent=cfg.min_extent,
            max_extent=cfg.max_extent,
            min_fill_ratio=cfg.min_fill_ratio,
            min_aspect_ratio=cfg.min_aspect_ratio,
        )
        return self._assign_track_ids(candidates, float(timestamp_seconds))

    def _assign_track_ids(self, candidates: list[dict], ts: float) -> list[BallDetection]:
        cfg = self.config
        stale_ids = [
            tid for tid, trk in self._tracks.items() if (ts - trk.last_seen) > cfg.track_ttl_s
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        used_tracks: set[int] = set()
        detections: list[BallDetection] = []

        for cand in candidates:
            cx = cand["x"]
            cy = cand["y"]
            radius = cand["r"]
            bx, by, bw, bh = cand["bbox"]

            best_id: int | None = None
            best_dist = cfg.max_track_distance_px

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
                    bbox_x=bx,
                    bbox_y=by,
                    bbox_w=bw,
                    bbox_h=bh,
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
    """Dashboard wrapper running the exact zip YellowBallDetector logic with coasting & bboxes."""

    def __init__(
        self,
        hsv_lower: tuple[int, int, int] = YELLOW_HSV_LOWER,
        hsv_upper: tuple[int, int, int] = YELLOW_HSV_UPPER,
        min_area_px: float = 120.0,
        min_circularity: float = 0.65,
        min_solidity: float = 0.85,
        min_extent: float = 0.65,
        max_extent: float = 0.89,
        min_fill_ratio: float = 0.66,
        min_aspect_ratio: float = 0.70,
        min_radius_px: float = 6.0,
        max_radius_px: float = 340.0,
        max_match_dist_px: float = 140.0,
        confirm_frames: int = 1,
        max_coast_frames: int = 4,
        track_ttl_s: float = 0.60,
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

        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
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
        candidates, mask = detect_yellow_spheres(
            frame,
            hsv_lower=self.hsv_lower,
            hsv_upper=self.hsv_upper,
            blur_kernel=5,
            morph_kernel=self._morph_kernel,
            min_area_px=self.min_area_px,
            min_radius_px=self.min_radius_px,
            max_radius_px=self.max_radius_px,
            min_circularity=self.min_circularity,
            min_solidity=self.min_solidity,
            min_extent=self.min_extent,
            max_extent=self.max_extent,
            min_fill_ratio=self.min_fill_ratio,
            min_aspect_ratio=self.min_aspect_ratio,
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
                tr["vx"] = 0.6 * vx + 0.4 * tr["vx"]
                tr["vy"] = 0.6 * vy + 0.4 * tr["vy"]
                tr["x"] = 0.82 * det["x"] + 0.18 * tr["x"]
                tr["y"] = 0.82 * det["y"] + 0.18 * tr["y"]
                tr["r"] = 0.72 * det["r"] + 0.28 * tr["r"]
                tr["bbox"] = det["bbox"]
                tr["circularity"] = det["circularity"]
                tr["area"] = det["area"]
                tr["confidence"] = det["confidence"]
                tr["last_seen"] = ts
                tr["missed"] = 0
                tr["coasting"] = False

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
                bx, by, bw, bh = tr["bbox"]
                tr["bbox"] = [int(round(tr["x"] - bw * 0.5)), int(round(tr["y"] - bh * 0.5)), bw, bh]
                tr["vx"] *= 0.85
                tr["vy"] *= 0.85
        for tid in expired:
            del self._tracks[tid]

        used_pending: set[int] = set()
        next_pending: list[dict] = []
        for ci, det in enumerate(candidates):
            if ci in used_cands:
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
                    "bbox": det["bbox"],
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

        confirmed = [dict(tr) for tr in self._tracks.values()]
        confirmed.sort(key=lambda t: t["r"], reverse=True)
        return confirmed
