"""Strict daylight/Pi-Cam HSV + shape yellow ball detector with persistent entity IDs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from taurus.config import ProvisionalConfig, YellowDetectorConfig, provisional_config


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
        blur_k = max(3, int(cfg.blur_kernel) | 1)
        blurred = cv2.GaussianBlur(frame, (blur_k, blur_k), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        lower = np.array(cfg.hsv_lower, dtype=np.uint8)
        upper = np.array(cfg.hsv_upper, dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates: list[dict] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < cfg.min_area_px:
                continue

            perimeter = float(cv2.arcLength(cnt, True))
            if perimeter <= 1e-6:
                continue

            circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
            if circularity < cfg.min_circularity:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            if hull_area <= 1e-6:
                continue
            solidity = area / hull_area
            if solidity < cfg.min_solidity:
                continue

            _, _, bw, bh = cv2.boundingRect(cnt)
            bbox_area = float(bw * bh)
            if bbox_area <= 1e-6:
                continue
            extent = area / bbox_area
            if extent < cfg.min_extent or extent > cfg.max_extent:
                continue

            aspect_ratio = float(min(bw, bh)) / float(max(bw, bh))
            if aspect_ratio < cfg.min_aspect_ratio:
                continue

            (cx, cy), enc_radius = cv2.minEnclosingCircle(cnt)
            if enc_radius < cfg.min_radius_px or enc_radius > cfg.max_radius_px:
                continue

            circle_area = math.pi * float(enc_radius) * float(enc_radius)
            fill_ratio = area / max(circle_area, 1e-6)
            if fill_ratio < cfg.min_fill_ratio:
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
                    "cx": float(cx),
                    "cy": float(cy),
                    "radius": refined_r,
                    "circularity": circularity,
                    "solidity": solidity,
                    "extent": extent,
                    "area": area,
                    "fill_ratio": fill_ratio,
                    "confidence": confidence,
                }
            )

        candidates.sort(key=lambda item: item["radius"], reverse=True)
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
            cx = cand["cx"]
            cy = cand["cy"]
            radius = cand["radius"]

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
    """High-precision, anti-flicker yellow ball detector with two-tier hysteresis.

    - Strict acquisition gate (matching YellowBallDetector's circularity, solidity, extent,
      fill_ratio, aspect_ratio + vivid yellow HSV + multi-frame confirmation) so random room
      objects (skin, wood, walls, boxes, polygons) are NEVER classified as yellow balls.
    - Track-maintenance hysteresis + short coast hold so an already-confirmed yellow ball does
      not flicker in and out during fast movement or brief motion blur.
    """

    def __init__(
        self,
        hsv_lower: tuple[int, int, int] = (19, 100, 90),
        hsv_upper: tuple[int, int, int] = (36, 255, 255),
        min_area_px: float = 250.0,
        min_circularity: float = 0.65,
        min_solidity: float = 0.85,
        min_extent: float = 0.62,
        max_extent: float = 0.89,
        min_fill_ratio: float = 0.65,
        min_aspect_ratio: float = 0.72,
        min_radius_px: float = 10.0,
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

    def _extract_candidates(self, mask: np.ndarray, frame_w: int, frame_h: int) -> list[dict]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scale = max(1.0, frame_w / 640.0)
        eff_min_area = self.min_area_px * min(scale * scale, 1.5)
        relaxed_min_area = max(120.0, eff_min_area * 0.60)
        cands: list[dict] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < relaxed_min_area:
                continue
            perim = float(cv2.arcLength(cnt, True))
            if perim <= 1e-6:
                continue
            circularity = (4.0 * math.pi * area) / (perim * perim)
            # Early reject anything far from circular
            if circularity < max(0.50, self.min_circularity - 0.12):
                continue

            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            if hull_area <= 1e-6:
                continue
            solidity = area / hull_area
            if solidity < max(0.72, self.min_solidity - 0.11):
                continue

            _, _, bw, bh = cv2.boundingRect(cnt)
            bbox_area = float(bw * bh)
            if bbox_area <= 1e-6:
                continue
            extent = area / bbox_area
            if extent < (self.min_extent - 0.10) or extent > (self.max_extent + 0.04):
                continue

            aspect = float(min(bw, bh)) / float(max(bw, bh))
            if aspect < max(0.58, self.min_aspect_ratio - 0.12):
                continue

            (x, y), enc_r = cv2.minEnclosingCircle(cnt)
            if enc_r < max(7.0, self.min_radius_px - 2.0) or enc_r > self.max_radius_px:
                continue

            circle_area = math.pi * float(enc_r) * float(enc_r)
            fill_ratio = area / max(circle_area, 1e-6)
            if fill_ratio < max(0.54, self.min_fill_ratio - 0.11):
                continue

            m = cv2.moments(cnt)
            if m["m00"] > 1e-6:
                cx = float(m["m10"] / m["m00"])
                cy = float(m["m01"] / m["m00"])
            else:
                cx, cy = float(x), float(y)

            equiv_r = math.sqrt(area / math.pi)
            refined_r = 0.5 * float(enc_r) + 0.5 * equiv_r

            passes_strict = (
                area >= eff_min_area
                and enc_r >= self.min_radius_px
                and circularity >= self.min_circularity
                and solidity >= self.min_solidity
                and self.min_extent <= extent <= self.max_extent
                and aspect >= self.min_aspect_ratio
                and fill_ratio >= self.min_fill_ratio
            )
            confidence = min(1.0, (min(circularity, 1.0) + solidity + min(fill_ratio, 1.0)) / 3.0)

            cands.append(
                {
                    "color": "YELLOW",
                    "x": cx,
                    "y": cy,
                    "r": refined_r,
                    "area": area,
                    "circularity": round(circularity, 3),
                    "solidity": round(solidity, 3),
                    "fill_ratio": round(fill_ratio, 3),
                    "confidence": round(confidence, 3),
                    "strict": passes_strict,
                }
            )

        cands.sort(key=lambda d: (d["strict"], d["confidence"], d["r"]), reverse=True)
        return cands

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
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lower = np.array(self.hsv_lower, dtype=np.uint8)
        upper = np.array(self.hsv_upper, dtype=np.uint8)

        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)

        candidates = self._extract_candidates(mask, w, h)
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

        # 2. Coast briefly on unmatched confirmed tracks to prevent 1-second flicker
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

        # 3. Only STRICT candidates can enter / advance the pending confirmation buffer
        next_pending: list[dict] = []
        for ci, det in enumerate(candidates):
            if ci in used_cands or not det["strict"]:
                continue

            matched_p = None
            best_pd = max_dist * 0.7
            for p in self._pending:
                d = math.hypot(p["x"] - det["x"], p["y"] - det["y"])
                if d < best_pd:
                    best_pd = d
                    matched_p = p

            hits = (matched_p["hits"] + 1) if matched_p is not None else 1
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
                next_pending.append({"x": det["x"], "y": det["y"], "hits": hits, "last_seen": ts})

        self._pending = next_pending

        # Return confirmed tracks sorted by size (largest / closest first)
        confirmed = [dict(tr) for tr in self._tracks.values()]
        confirmed.sort(key=lambda t: t["r"], reverse=True)
        return confirmed
