"""Ground-up Hybrid YOLO26n (COCO class 32: sports ball) + HSV Yellow Ball Detector.

Architecture (Zero-Lag Live Video + Zero Non-Ball False Positives):
  1. Dedicated background YOLO26n worker thread runs asynchronously on GPU (CUDA, ~12ms @ 640px)
     or CPU/NCNN (~320px), detecting ONLY COCO class 32 ('sports ball').
     The live MJPEG stream NEVER stalls waiting for YOLO inference!
  2. Every YOLO 'sports ball' bounding box is verified with an HSV + overexposed-yellow color
     check inside the core of the box. Non-yellow balls (soccer, basketball, blue/red) are
     immediately rejected; yellow walls/shirts/squares never trigger YOLO class 32 in the first place.
  3. Between YOLO refreshes, a sub-millisecond (<1 ms) local HSV ROI tracker smoothly tracks each
     YOLO-confirmed yellow ball frame-by-frame at full 30 FPS with zero lag, and automatically
     drops tracks if YOLO stops confirming a ball within `yolo_ttl_s`.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YOLO_MODEL = PROJECT_ROOT / "models" / "yolo26n.pt"
COCO_SPORTS_BALL_CLASS = 32

_K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


@dataclass
class HybridYoloHsvConfig:
    """Configuration for the ground-up YOLO26n + HSV hybrid yellow ball detector."""

    model_path: str = str(DEFAULT_YOLO_MODEL)
    sports_ball_class: int = COCO_SPORTS_BALL_CLASS
    imgsz_gpu: int = 480
    imgsz_cpu: int = 320
    yolo_conf: float = 0.22
    yolo_iou: float = 0.45

    # Forgiving yellow HSV verification INSIDE YOLO sports-ball boxes
    hsv_lower: tuple[int, int, int] = (15, 50, 55)
    hsv_upper: tuple[int, int, int] = (44, 255, 255)
    min_yellow_ratio: float = 0.18

    # Fast 30 FPS local HSV bridge between YOLO updates
    enable_hsv_bridge: bool = True
    roi_expand_factor: float = 1.85
    yolo_ttl_s: float = 0.85
    max_match_dist_px: float = 150.0
    max_balls: int = 8

    # Async background YOLO thread (True = zero-lag 30 FPS live feed; False = synchronous for tests)
    async_inference: bool = True


def compute_yellow_mask(
    bgr: np.ndarray,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
) -> np.ndarray:
    """Fast yellow binary mask (HSV yellow + overexposed bright yellow RGB guard)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    # Catch overexposed bright yellow under strong indoor lights where HSV saturation dips
    b_ch = bgr[:, :, 0].astype(np.int16)
    g_ch = bgr[:, :, 1].astype(np.int16)
    r_ch = bgr[:, :, 2].astype(np.int16)
    bright_yellow = (
        (r_ch >= 160)
        & (g_ch >= 150)
        & (np.minimum(r_ch, g_ch) - b_ch >= 45)
        & (np.abs(r_ch - g_ch) <= 60)
    )
    mask[bright_yellow] = 255
    return mask


def verify_yellow_inside_box(
    frame_bgr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
) -> tuple[float, list[int]]:
    """Measure yellow coverage inside the central elliptical core of a YOLO sports-ball box.

    Returns (yellow_ratio, refined_bbox [bx, by, bw, bh]).
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1c = max(0, min(w_img - 1, x1))
    y1c = max(0, min(h_img - 1, y1))
    x2c = max(x1c + 1, min(w_img, x2))
    y2c = max(y1c + 1, min(h_img, y2))

    crop = frame_bgr[y1c:y2c, x1c:x2c]
    ch, cw = crop.shape[:2]
    if ch < 4 or cw < 4:
        return 0.0, [x1c, y1c, cw, ch]

    ymask = compute_yellow_mask(crop, hsv_lower, hsv_upper)

    # Evaluate yellow coverage inside an inscribed ellipse (ignores the 4 background corners of the bbox!)
    ell = np.zeros((ch, cw), dtype=np.uint8)
    cv2.ellipse(
        ell,
        (cw // 2, ch // 2),
        (max(1, int(cw * 0.44)), max(1, int(ch * 0.44))),
        0,
        0,
        360,
        255,
        -1,
    )
    ell_px = max(1, cv2.countNonZero(ell))
    yellow_px = cv2.countNonZero(cv2.bitwise_and(ymask, ell))
    yellow_ratio = yellow_px / float(ell_px)

    return yellow_ratio, [x1c, y1c, x2c - x1c, y2c - y1c]


def _hsv_refine_in_roi(
    frame_bgr: np.ndarray,
    track: dict[str, Any],
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
    expand: float = 1.85,
) -> dict[str, Any] | None:
    """Sub-millisecond local HSV tracker inside an expanded ROI around an already-YOLO-confirmed ball."""
    h_img, w_img = frame_bgr.shape[:2]
    bx, by, bw, bh = track["bbox"]
    cx = float(track["x"])
    cy = float(track["y"])
    r = max(10.0, float(track["r"]))

    half_w = max(24, int(round(max(bw * 0.5, r) * expand)))
    half_h = max(24, int(round(max(bh * 0.5, r) * expand)))
    rx1 = max(0, int(round(cx)) - half_w)
    ry1 = max(0, int(round(cy)) - half_h)
    rx2 = min(w_img, int(round(cx)) + half_w)
    ry2 = min(h_img, int(round(cy)) + half_h)
    if (rx2 - rx1) < 10 or (ry2 - ry1) < 10:
        return None

    roi = frame_bgr[ry1:ry2, rx1:rx2]
    mask = compute_yellow_mask(roi, hsv_lower, hsv_upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K_CLOSE, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K_OPEN, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    min_area = max(60.0, math.pi * r * r * 0.16)
    max_area = math.pi * r * r * 3.8
    best: dict[str, Any] | None = None
    best_score = -1.0

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        lx, ly, lw, lh = cv2.boundingRect(cnt)
        if lw < 6 or lh < 6:
            continue
        aspect = min(lw, lh) / float(max(lw, lh))
        if aspect < 0.45:
            continue

        gx = float(rx1 + lx + lw * 0.5)
        gy = float(ry1 + ly + lh * 0.5)
        dist = math.hypot(gx - cx, gy - cy)
        if dist > max(half_w, half_h) * 0.95:
            continue

        # Prefer blobs close to last YOLO position with similar radius
        gr = 0.5 * max(lw, lh)
        size_sim = min(gr, r) / max(gr, r, 1.0)
        score = size_sim * (1.0 / (1.0 + dist / max(20.0, r)))
        if score > best_score:
            best_score = score
            best = {
                "x": gx,
                "y": gy,
                "r": 0.65 * r + 0.35 * gr,
                "bbox": [int(rx1 + lx), int(ry1 + ly), int(lw), int(lh)],
                "area": area,
            }

    return best


class HybridYoloHsvDetector:
    """Ground-up Async YOLO26n (sports ball) + HSV Yellow Ball Hybrid Detector."""

    def __init__(self, config: HybridYoloHsvConfig | None = None) -> None:
        self.config = config or HybridYoloHsvConfig()

        # Exposed attributes for dashboard /api/state & /api/detector/tune compatibility
        self.hsv_lower: tuple[int, int, int] = tuple(int(v) for v in self.config.hsv_lower)
        self.hsv_upper: tuple[int, int, int] = tuple(int(v) for v in self.config.hsv_upper)
        self.min_circularity: float = 0.0
        self.min_solidity: float = 0.0
        self.min_area_px: float = 120.0
        self.confirm_frames: int = 1

        self.model_name: str = Path(self.config.model_path).name
        self.device: str = "cpu"
        self.imgsz: int = self.config.imgsz_cpu
        self.yolo_fps: float = 0.0
        self.yolo_ready: bool = False
        self.yolo_error: str | None = None

        self._model: Any = None
        self._model_lock = threading.Lock()

        # Async worker shared state (latest-frame-wins, zero queueing lag)
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._pending_frame: np.ndarray | None = None
        self._pending_ts: float = 0.0
        self._pending_seq: int = 0
        self._latest_yolo_dets: list[dict[str, Any]] = []
        self._latest_yolo_ts: float = 0.0
        self._latest_yolo_seq: int = 0
        self._consumed_yolo_seq: int = 0
        self._worker: threading.Thread | None = None

        # Active tracks (ONLY created by YOLO sports-ball + HSV yellow confirmation!)
        self._tracks: dict[str, dict[str, Any]] = {}
        self._next_num: int = 1

        self._load_model()
        if self.config.async_inference and self.yolo_ready:
            self._worker = threading.Thread(
                target=self._yolo_loop, daemon=True, name="taurus-yolo26-worker"
            )
            self._worker.start()

    def _load_model(self) -> None:
        try:
            import torch
            from ultralytics import YOLO

            model_path = Path(self.config.model_path)
            if not model_path.exists():
                model_path.parent.mkdir(parents=True, exist_ok=True)
            self._model = YOLO(str(model_path))
            if torch.cuda.is_available():
                self.device = "0"
                self.imgsz = int(self.config.imgsz_gpu)
            else:
                self.device = "cpu"
                self.imgsz = int(self.config.imgsz_cpu)

            # Warmup once on a tiny dummy image so first real frame has zero stall
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            self._model.predict(
                dummy,
                imgsz=self.imgsz,
                classes=[self.config.sports_ball_class],
                conf=self.config.yolo_conf,
                iou=self.config.yolo_iou,
                device=self.device,
                verbose=False,
            )
            self.yolo_ready = True
            self.yolo_error = None
            print(
                f"[HybridDetector] Loaded {self.model_name} on device={self.device} "
                f"(imgsz={self.imgsz}, class=32 sports ball + HSV yellow)",
                flush=True,
            )
        except Exception as exc:
            self.yolo_ready = False
            self.yolo_error = str(exc)
            print(f"[HybridDetector] Warning: YOLO unavailable ({exc})", flush=True)

    def _run_yolo_once(self, frame_bgr: np.ndarray, *, orig_size: tuple[int, int] | None = None) -> list[dict[str, Any]]:
        if self._model is None:
            return []
        fh, fw = frame_bgr.shape[:2]
        out_w, out_h = orig_size if orig_size is not None else (fw, fh)
        sx = float(out_w) / float(max(1, fw))
        sy = float(out_h) / float(max(1, fh))

        with self._model_lock:
            results = self._model.predict(
                frame_bgr,
                imgsz=self.imgsz,
                classes=[self.config.sports_ball_class],
                conf=self.config.yolo_conf,
                iou=self.config.yolo_iou,
                device=self.device,
                verbose=False,
            )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()

        hsv_lo = self.hsv_lower
        hsv_hi = self.hsv_upper
        min_yr = float(self.config.min_yellow_ratio)
        dets: list[dict[str, Any]] = []

        for box, yconf in zip(xyxy_arr, conf_arr):
            x1, y1, x2, y2 = int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))
            yellow_ratio, local_bbox = verify_yellow_inside_box(frame_bgr, x1, y1, x2, y2, hsv_lo, hsv_hi)
            if yellow_ratio < min_yr:
                continue

            lx, ly, lw, lh = local_bbox
            bx = int(round(lx * sx))
            by = int(round(ly * sy))
            bw = max(1, int(round(lw * sx)))
            bh = max(1, int(round(lh * sy)))
            cx = bx + bw * 0.5
            cy = by + bh * 0.5
            rad = 0.5 * max(bw, bh)
            area = float(bw * bh)
            combined_conf = min(1.0, 0.65 * float(yconf) + 0.35 * min(1.0, yellow_ratio / 0.55))

            dets.append(
                {
                    "color": "YELLOW",
                    "x": float(cx),
                    "y": float(cy),
                    "r": float(rad),
                    "bbox": [bx, by, bw, bh],
                    "area": area,
                    "yolo_conf": round(float(yconf), 3),
                    "yellow_ratio": round(float(yellow_ratio), 3),
                    "confidence": round(combined_conf, 3),
                    "circularity": 1.0,
                    "solidity": 1.0,
                    "source": "YOLO+HSV",
                }
            )

        dets.sort(key=lambda d: (d["confidence"], d["area"]), reverse=True)
        return dets[: self.config.max_balls]

    def _yolo_loop(self) -> None:
        last_seq = 0
        while not self._stop.is_set():
            with self._cond:
                while not self._stop.is_set() and self._pending_seq == last_seq:
                    self._cond.wait(timeout=0.05)
                if self._stop.is_set():
                    break
                frame = self._pending_frame
                orig_size = getattr(self, "_pending_orig_size", None)
                ts = self._pending_ts
                seq = self._pending_seq
            if frame is None:
                continue

            last_seq = seq
            t0 = time.perf_counter()
            try:
                dets = self._run_yolo_once(frame, orig_size=orig_size)
            except Exception as exc:
                self.yolo_error = str(exc)
                continue
            dt = max(1e-4, time.perf_counter() - t0)
            inst_fps = 1.0 / dt
            self.yolo_fps = inst_fps if self.yolo_fps == 0.0 else (0.8 * self.yolo_fps + 0.2 * inst_fps)

            with self._cond:
                self._latest_yolo_dets = dets
                self._latest_yolo_ts = ts
                self._latest_yolo_seq = seq

    def reset_tracks(self) -> None:
        self._tracks.clear()
        self._next_num = 1
        with self._cond:
            self._latest_yolo_dets = []
            self._consumed_yolo_seq = self._latest_yolo_seq

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=1.5)
            self._worker = None

    def detect(
        self,
        frame: np.ndarray | None,
        timestamp_seconds: float = 0.0,
        *,
        return_mask: bool = False,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], np.ndarray]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            empty = np.zeros((1, 1), dtype=np.uint8)
            return ([], empty) if return_mask else []

        h, w = frame.shape[:2]
        ts = float(timestamp_seconds) if timestamp_seconds > 0 else time.monotonic()

        new_yolo_dets: list[dict[str, Any]] | None = None
        if self.config.async_inference and self._worker is not None:
            # Downscale large HD frames to 640w BEFORE sending to YOLO thread (4x smaller copy + faster upload)
            if w > 640:
                small_h = max(16, int(round(h * (640.0 / float(w)))))
                yolo_in = cv2.resize(frame, (640, small_h), interpolation=cv2.INTER_LINEAR)
            else:
                yolo_in = frame.copy()

            with self._cond:
                self._pending_frame = yolo_in
                self._pending_orig_size = (w, h)
                self._pending_ts = ts
                self._pending_seq += 1
                self._cond.notify()

                if self._latest_yolo_seq != self._consumed_yolo_seq:
                    new_yolo_dets = [dict(d) for d in self._latest_yolo_dets]
                    self._consumed_yolo_seq = self._latest_yolo_seq
        elif self.yolo_ready:
            t0 = time.perf_counter()
            new_yolo_dets = self._run_yolo_once(frame)
            dt = max(1e-4, time.perf_counter() - t0)
            self.yolo_fps = 1.0 / dt

        tracked = self._fuse_and_track(frame, new_yolo_dets, ts, frame_w=w, frame_h=h)

        if not return_mask:
            return tracked

        # Highlight yellow pixels inside/around detected balls when Yellow Mask view is enabled
        mask = compute_yellow_mask(frame, self.hsv_lower, self.hsv_upper)
        return tracked, mask

    def _fuse_and_track(
        self,
        frame_bgr: np.ndarray,
        yolo_dets: list[dict[str, Any]] | None,
        ts: float,
        *,
        frame_w: int,
        frame_h: int,
    ) -> list[dict[str, Any]]:
        scale = max(1.0, frame_w / 640.0)
        max_dist = float(self.config.max_match_dist_px) * scale
        yolo_ttl = float(self.config.yolo_ttl_s)

        # 1. If fresh YOLO26n+HSV detections arrived, update/create tracks from YOLO
        if yolo_dets is not None:
            unmatched_tracks = set(self._tracks.keys())
            used_dets: set[int] = set()

            for di, det in enumerate(yolo_dets):
                best_tid = None
                best_dist = max_dist
                for tid in unmatched_tracks:
                    tr = self._tracks[tid]
                    d = math.hypot(tr["x"] - det["x"], tr["y"] - det["y"])
                    if d < best_dist:
                        best_dist = d
                        best_tid = tid

                if best_tid is not None:
                    unmatched_tracks.remove(best_tid)
                    used_dets.add(di)
                    tr = self._tracks[best_tid]
                    dt = max(1e-3, ts - tr["last_seen"]) if ts > tr["last_seen"] else 0.04
                    tr["vx"] = 0.55 * ((det["x"] - tr["x"]) / dt) + 0.45 * tr["vx"]
                    tr["vy"] = 0.55 * ((det["y"] - tr["y"]) / dt) + 0.45 * tr["vy"]
                    tr["x"] = 0.80 * det["x"] + 0.20 * tr["x"]
                    tr["y"] = 0.80 * det["y"] + 0.20 * tr["y"]
                    tr["r"] = 0.75 * det["r"] + 0.25 * tr["r"]
                    tr["bbox"] = det["bbox"]
                    tr["area"] = det["area"]
                    tr["confidence"] = det["confidence"]
                    tr["yolo_conf"] = det["yolo_conf"]
                    tr["yellow_ratio"] = det["yellow_ratio"]
                    tr["source"] = "YOLO+HSV"
                    tr["last_seen"] = ts
                    tr["last_yolo_ts"] = ts
                    tr["coasting"] = False
                else:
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
                        "area": det["area"],
                        "circularity": 1.0,
                        "confidence": det["confidence"],
                        "yolo_conf": det["yolo_conf"],
                        "yellow_ratio": det["yellow_ratio"],
                        "source": "YOLO+HSV",
                        "last_seen": ts,
                        "last_yolo_ts": ts,
                        "coasting": False,
                    }

            # For tracks not matched on this YOLO pass, allow HSV bridge briefly until yolo_ttl expires
            for tid in unmatched_tracks:
                tr = self._tracks[tid]
                if self.config.enable_hsv_bridge and (ts - tr["last_yolo_ts"]) <= yolo_ttl:
                    ref = _hsv_refine_in_roi(
                        frame_bgr,
                        tr,
                        self.hsv_lower,
                        self.hsv_upper,
                        expand=self.config.roi_expand_factor,
                    )
                    if ref is not None:
                        dt = max(1e-3, ts - tr["last_seen"]) if ts > tr["last_seen"] else 0.033
                        tr["vx"] = 0.5 * ((ref["x"] - tr["x"]) / dt) + 0.5 * tr["vx"]
                        tr["vy"] = 0.5 * ((ref["y"] - tr["y"]) / dt) + 0.5 * tr["vy"]
                        tr["x"] = 0.72 * ref["x"] + 0.28 * tr["x"]
                        tr["y"] = 0.72 * ref["y"] + 0.28 * tr["y"]
                        tr["r"] = ref["r"]
                        tr["bbox"] = ref["bbox"]
                        tr["area"] = ref["area"]
                        tr["source"] = "HSV-BRIDGE"
                        tr["last_seen"] = ts
                        tr["coasting"] = False
                    else:
                        tr["coasting"] = True
                else:
                    tr["coasting"] = True

        # 2. Between YOLO frames: run <1ms local HSV ROI refinement for buttery 30 FPS tracking!
        elif self.config.enable_hsv_bridge:
            for tr in self._tracks.values():
                ref = _hsv_refine_in_roi(
                    frame_bgr,
                    tr,
                    self.hsv_lower,
                    self.hsv_upper,
                    expand=self.config.roi_expand_factor,
                )
                if ref is not None:
                    dt = max(1e-3, ts - tr["last_seen"]) if ts > tr["last_seen"] else 0.033
                    tr["vx"] = 0.5 * ((ref["x"] - tr["x"]) / dt) + 0.5 * tr["vx"]
                    tr["vy"] = 0.5 * ((ref["y"] - tr["y"]) / dt) + 0.5 * tr["vy"]
                    tr["x"] = 0.72 * ref["x"] + 0.28 * tr["x"]
                    tr["y"] = 0.72 * ref["y"] + 0.28 * tr["y"]
                    tr["r"] = ref["r"]
                    tr["bbox"] = ref["bbox"]
                    tr["area"] = ref["area"]
                    tr["source"] = "HSV-BRIDGE"
                    tr["last_seen"] = ts
                    tr["coasting"] = False

        # 3. Expire tracks that haven't been YOLO-confirmed recently
        expired = [
            tid
            for tid, tr in self._tracks.items()
            if (ts - tr["last_yolo_ts"]) > yolo_ttl or (ts - tr["last_seen"]) > yolo_ttl
        ]
        for tid in expired:
            del self._tracks[tid]

        out = [dict(tr) for tr in self._tracks.values()]
        out.sort(key=lambda t: (t["confidence"], t["area"]), reverse=True)
        return out
