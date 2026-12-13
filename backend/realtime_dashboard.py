"""Taurus Real-Time Tracking, Hand Gesture & Pan-Tilt Calibration Dashboard Server.

Live-only (no simulation) control center providing:
  - Start Stream / Stop Stream controls for the Raspberry Pi MJPEG feed (with 180-deg upside-down orientation fix)
  - Enable Gesture / Stop Gesture controls for PC webcam MediaPipe dual-hand tracking
  - Forgiving real-time yellow ball detection with live HSV/circularity sliders + Mask overlay toggle
  - Click-to-Lock on the live Pi feed OR Left-Pointer + Right-Fist lock + Left-Circle turn triggers
  - Jitter-free, exit-only pan-tilt tracking: NEVER moves when unlocked or while the locked ball is in frame;
    ONLY executes a clean, cooldown-gated turn when the locked ball exits the frame
  - Full pan-tilt calibration controls (D-pad jog, Center, Set Zero Trim, Invert Pan/Tilt, Pan/Tilt Test Sweeps,
    Limits, Slew Speed, Exit Step size, and Detach/Relax Servos)

Usage:
  .venv\\Scripts\\python.exe backend\\realtime_dashboard.py --pi-host pihost.local --port 8001
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.yellow_mask_tracker import YellowMaskConfig, YellowMaskDetector, estimate_ball_3d
from digital_twin.pipeline import CustomPiStreamReader
from taurus.config import provisional_config
from taurus.tracking.boundary_tracker import AsyncPiServoSender, BoundaryPanTiltController
from taurus.tracking.stable_tracker import (
    StableBallTracker,
    draw_tracker_overlay,
    load_stable_tracker_config,
)
from taurus.vision.hand_gestures import (
    CAM_H,
    CAM_W,
    HandGestureEngine,
    find_ball_under_cursor,
    resolve_locked_ball,
)

DASHBOARD_HTML = Path(__file__).resolve().parent / "realtime_dashboard.html"
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


def _encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def _make_placeholder(width: int, height: int, title: str, subtitle: str, accent=(56, 189, 248)) -> bytes:
    img = np.full((height, width, 3), (12, 16, 22), dtype=np.uint8)
    # Subtle grid
    for x in range(0, width, 64):
        cv2.line(img, (x, 0), (x, height), (20, 27, 37), 1)
    for y in range(0, height, 64):
        cv2.line(img, (0, y), (width, y), (20, 27, 37), 1)
    cx, cy = width // 2, height // 2
    cv2.circle(img, (cx, cy - 36), 24, accent, 2, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    cv2.putText(img, title, (cx - tw // 2, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (230, 237, 243), 2, cv2.LINE_AA)
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.putText(img, subtitle, (cx - sw // 2, cy + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 160, 185), 1, cv2.LINE_AA)
    return _encode_jpeg(img, quality=80)


class FrameSlot:
    """Thread-safe single-slot JPEG frame broadcaster for MJPEG endpoints."""

    def __init__(self, initial_jpeg: bytes) -> None:
        self._cond = threading.Condition()
        self._jpeg = initial_jpeg
        self._seq = 1

    def put(self, jpeg: bytes) -> None:
        if not jpeg:
            return
        with self._cond:
            self._jpeg = jpeg
            self._seq += 1
            self._cond.notify_all()

    def get_current(self) -> tuple[bytes, int]:
        with self._cond:
            return self._jpeg, self._seq

    def wait_next(self, last_seq: int, timeout: float = 0.5) -> tuple[bytes, int]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._jpeg, self._seq


def _open_local_webcam(index: int) -> cv2.VideoCapture:
    """Open local laptop webcam using OpenCV's default backend first (matching proven gesture script)."""
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    cap.release()
    if os.name == "nt":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    return cap


def _find_live_laptop_webcam(max_index: int = 4) -> int | None:
    """Auto-select the real integrated laptop webcam and skip static virtual cameras (e.g. DroidCam)."""
    fallback_idx: int | None = None
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        ok1, f1 = cap.read()
        time.sleep(0.08)
        ok2, f2 = cap.read()
        cap.release()
        if not (ok1 and ok2 and f1 is not None and f2 is not None):
            continue
        if fallback_idx is None:
            fallback_idx = idx
        uniq = len(np.unique(f1[::8, ::8]))
        diff = float(np.abs(f1[::8, ::8].astype(np.float32) - f2[::8, ::8].astype(np.float32)).mean())
        # Real laptop webcams have rich natural pixel distribution and sensor noise between frames;
        # static virtual placeholders (e.g. DroidCam idle card) have <= 16 unique values and 0.0 diff.
        if uniq > 20 and diff > 0.01:
            return idx
    return fallback_idx


class RealtimeDashboardRuntime:
    """Manages Pi camera stream, webcam hand gestures, yellow ball tracking, and jitter-free pan-tilt."""

    def __init__(
        self,
        pi_host: str = "pihost.local",
        pi_stream_port: int = 7123,
        pi_servo_port: int = 7124,
        webcam_index: int = -1,
        model_path: Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.pi_host = pi_host
        self.pi_stream_port = pi_stream_port
        self.pi_servo_port = pi_servo_port
        self.webcam_index = webcam_index
        self.model_path = Path(model_path)

        self.cfg = provisional_config()
        self.tracker_cfg = load_stable_tracker_config()
        self.detector = YellowMaskDetector(YellowMaskConfig())
        self.servo_sender = AsyncPiServoSender(self.pi_host, self.pi_servo_port, enabled=True)
        # Evidence-gated 4-state tracker (TRACKING / CHECKING / FOLLOWING / HOLDING)
        self.stable_tracker = StableBallTracker(config=self.tracker_cfg, sender=self.servo_sender)
        # Keep legacy boundary_ctrl reference synced for calibration endpoints
        self.boundary_ctrl = BoundaryPanTiltController(
            config=self.cfg,
            sender=self.servo_sender,
            exit_only=True,
            min_missing_frames=3,
        )
        self.boundary_ctrl.invert_pan = self.tracker_cfg.invert_pan
        self.boundary_ctrl.invert_tilt = self.tracker_cfg.invert_tilt

        # Runtime flags
        self.stream_active = False
        self.gesture_active = False
        self.pi_hw_rotate_180 = False
        # Camera is mounted upside down: default software flip ON unless Pi reports hardware rotate_180=True
        self.flip_180 = True
        self.show_mask = False
        self.aim_assist_on = True
        self.exit_track_enabled = True

        # Gimbal state & calibration cache
        self.pan_deg = 0.0
        self.tilt_deg = 0.0
        self.pan_offset_deg = 0.0
        self.tilt_offset_deg = 0.0
        self.pan_limit_deg = 90.0
        self.tilt_limit_deg = 90.0
        self.slew_deg_per_sec = 120.0
        self.servo_backend = "unknown"
        self.pwm_driver = "unknown"
        self.pan_attached = False
        self.tilt_attached = False
        self._test_running = False
        self._scan_running = False
        self._scan_stop = threading.Event()
        self._scan_status = ""

        # Tracking / Lock state
        self._lock = threading.Lock()
        self.locked_id: str | None = None
        self.lock_source: str | None = None  # "gesture" | "manual"
        self.hover_id: str | None = None
        self.last_known_pos: tuple[float, float] | None = None
        self.snap_pt: list[float] | None = None
        self.latest_balls: list[dict[str, Any]] = []
        self.latest_frame_size = (1280, 720)
        self.pi_fps = 0.0
        self.gesture_fps = 0.0
        self.last_error: str | None = None

        # Gesture shared state (headless background tracking — no self-view video needed)
        self._gesture_lock = threading.Lock()
        self._gesture_state: dict[str, Any] = {
            "left_detected": False,
            "right_detected": False,
            "pointer_active": False,
            "index_only_active": False,
            "scan_pulse_steps": 0,
            "scan_pulse_cycles": 0,
            "scan_pulse_progress": 0.0,
            "cursor_pt": None,
            "right_fist_latched": False,
            "last_trigger_text": "",
            "last_trigger_until": 0.0,
        }

        self.events: deque[dict[str, Any]] = deque(maxlen=40)

        # MJPEG output slots (gesture feed only streams when Enable Gesture is active)
        self.pi_slot = FrameSlot(
            _make_placeholder(960, 540, "STREAM STOPPED", "Click 'Start Pi' or 'Start Stream' to begin real-time tracking", accent=(222, 168, 78))
        )
        self.gesture_slot = FrameSlot(
            _make_placeholder(CAM_W, CAM_H, "GESTURES OFF", "Click 'Enable Gesture' to start webcam feed", accent=(222, 168, 78))
        )

        # Worker threads
        self._stream_reader: CustomPiStreamReader | None = None
        self._stream_stop = threading.Event()
        self._stream_thread: threading.Thread | None = None

        self._gesture_stop = threading.Event()
        self._gesture_thread: threading.Thread | None = None

        self._log_event("system", "Dashboard initialized (exit-only anti-jitter pan-tilt ready)")

    def _log_event(self, kind: str, message: str, extra: dict[str, Any] | None = None) -> None:
        entry = {
            "t": time.strftime("%H:%M:%S"),
            "kind": kind,
            "message": message,
            "extra": extra or {},
        }
        self.events.appendleft(entry)
        print(f"[{entry['t']}][{kind}] {message}", flush=True)

    def _sync_pi_health(self) -> dict[str, Any] | None:
        url = f"http://{self.pi_host}:{self.pi_stream_port}/health"
        try:
            resp = httpx.get(url, timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                hw_rot = bool(data.get("rotate_180", False))
                self.pi_hw_rotate_180 = hw_rot
                # Auto-avoid double-flipping: if Pi already rotates 180 in hardware, turn off software flip!
                self.flip_180 = not hw_rot
                servo = data.get("servo") or {}
                self._ingest_servo_ack(servo)
                return data
        except Exception:
            pass
        return None

    def _ingest_servo_ack(self, ack: dict[str, Any] | None) -> None:
        if not ack or not ack.get("ok"):
            return
        if "pan_deg" in ack:
            self.pan_deg = float(ack["pan_deg"])
        if "tilt_deg" in ack:
            self.tilt_deg = float(ack["tilt_deg"])
        if "pan_offset_deg" in ack:
            self.pan_offset_deg = float(ack["pan_offset_deg"])
        if "tilt_offset_deg" in ack:
            self.tilt_offset_deg = float(ack["tilt_offset_deg"])
        if "backend" in ack:
            self.servo_backend = str(ack["backend"])
        if "pwm_driver" in ack:
            self.pwm_driver = str(ack["pwm_driver"])
        if "pan_attached" in ack:
            self.pan_attached = bool(ack["pan_attached"])
        if "tilt_attached" in ack:
            self.tilt_attached = bool(ack["tilt_attached"])
        if "slew_deg_per_sec" in ack:
            self.slew_deg_per_sec = float(ack["slew_deg_per_sec"])

    # ── Stream Start / Stop ─────────────────────────────────────────────────

    def start_stream(self) -> dict[str, Any]:
        if self.stream_active:
            return {"ok": True, "stream_active": True, "message": "Stream already running"}

        self.last_error = None
        health = self._sync_pi_health()
        if health is None:
            # Pi might still be coming up — keep software 180 flip enabled by default
            self.pi_hw_rotate_180 = False
            self.flip_180 = True
            self._log_event("stream", f"Connecting to {self.pi_host}:{self.pi_stream_port} (software 180° flip ON)")
        else:
            mode_txt = "Pi hardware 180° flip" if self.pi_hw_rotate_180 else "PC software 180° flip"
            self._log_event("stream", f"Connected to Pi ({mode_txt}; servo={self.servo_backend}/{self.pwm_driver})")
            # Push speed/accel limits, home pose & per-axis idle-detach policy from tracker_config.json
            self.servo_sender.send_async(self.tracker_cfg.servo_calibrate_payload())

        self._stream_stop.clear()
        self._stream_reader = CustomPiStreamReader(self.pi_host, self.pi_stream_port)
        self._stream_reader.start()
        self.stream_active = True
        self._stream_thread = threading.Thread(target=self._pi_loop, daemon=True, name="dash-pi-worker")
        self._stream_thread.start()
        return {"ok": True, "stream_active": True, "pi_hw_rotate_180": self.pi_hw_rotate_180, "flip_180": self.flip_180}

    def stop_stream(self) -> dict[str, Any]:
        if not self.stream_active:
            return {"ok": True, "stream_active": False}

        self._stream_stop.set()
        if self._stream_reader is not None:
            self._stream_reader.stop()
            self._stream_reader = None
        if self._stream_thread is not None:
            self._stream_thread.join(timeout=2.0)
            self._stream_thread = None

        self.stream_active = False
        self.pi_fps = 0.0
        with self._lock:
            self.latest_balls = []
            self.locked_id = None
            self.lock_source = None
            self.hover_id = None
            self.last_known_pos = None
            self.boundary_ctrl.reset()
            self.stable_tracker.reset()
        self.detector.reset_tracks()
        self.servo_sender.send_async({"type": "detach", "t": time.time()})
        self.pi_slot.put(
            _make_placeholder(960, 540, "PI CAMERA STREAM STOPPED", "Click 'Start Stream' to resume real-time tracking")
        )
        self._log_event("stream", "Pi stream stopped and servos detached")
        return {"ok": True, "stream_active": False}

    # ── Gesture Enable / Stop ───────────────────────────────────────────────

    def enable_gesture(self, webcam_index: int | None = None) -> dict[str, Any]:
        if self.gesture_active:
            return {"ok": True, "gesture_active": True, "message": "Gestures already active"}

        req_idx = self.webcam_index if webcam_index is None else int(webcam_index)
        if req_idx < 0:
            detected = _find_live_laptop_webcam()
            if detected is None:
                msg = "No live laptop webcam detected"
                self.last_error = msg
                self._log_event("error", msg)
                raise RuntimeError(msg)
            resolved_idx = detected
        else:
            resolved_idx = req_idx
        self.webcam_index = resolved_idx

        if not self.model_path.exists():
            msg = f"Missing hand landmarker model at {self.model_path}"
            self.last_error = msg
            self._log_event("error", msg)
            raise RuntimeError(msg)

        cap = _open_local_webcam(resolved_idx)
        if not cap.isOpened():
            cap.release()
            msg = f"Could not open laptop webcam index {resolved_idx}"
            self.last_error = msg
            self._log_event("error", msg)
            raise RuntimeError(msg)

        try:
            engine = HandGestureEngine(self.model_path)
        except Exception as exc:
            cap.release()
            self.last_error = str(exc)
            raise RuntimeError(f"Failed to load MediaPipe HandLandmarker: {exc}") from exc

        self._gesture_stop.clear()
        self.gesture_active = True
        self._gesture_thread = threading.Thread(
            target=self._gesture_loop,
            args=(cap, engine),
            daemon=True,
            name="dash-gesture-worker",
        )
        self._gesture_thread.start()
        self._log_event("gesture", f"Hand gestures enabled on laptop webcam #{resolved_idx} (640x480)")
        return {"ok": True, "gesture_active": True, "webcam_index": resolved_idx}

    def stop_gesture(self) -> dict[str, Any]:
        if not self.gesture_active:
            return {"ok": True, "gesture_active": False}

        self._gesture_stop.set()
        if self._gesture_thread is not None:
            self._gesture_thread.join(timeout=2.5)
            self._gesture_thread = None

        self.gesture_active = False
        self.gesture_fps = 0.0
        self._gesture_lock_reset()
        with self._lock:
            self.hover_id = None
            self.snap_pt = None
            if self.lock_source == "gesture":
                self.locked_id = None
                self.lock_source = None
                self.last_known_pos = None
                self.boundary_ctrl.reset()

        self.gesture_slot.put(
            _make_placeholder(CAM_W, CAM_H, "GESTURES OFF", "Click 'Enable Gesture' to start webcam feed", accent=(222, 168, 78))
        )
        self._log_event("gesture", "Hand gestures stopped and webcam released")
        return {"ok": True, "gesture_active": False}

    def _gesture_lock_reset(self) -> None:
        with self._gesture_lock:
            self._gesture_state = {
                "left_detected": False,
                "right_detected": False,
                "pointer_active": False,
                "index_only_active": False,
                "cursor_pt": None,
                "right_fist_latched": False,
                "last_circle_text": "",
                "last_circle_until": 0.0,
            }

    # ── Manual Lock / Unlock ────────────────────────────────────────────────

    def lock_at_normalized_point(self, nx: float, ny: float) -> dict[str, Any]:
        with self._lock:
            w, h = self.latest_frame_size
            px = max(0.0, min(1.0, float(nx))) * w
            py = max(0.0, min(1.0, float(ny))) * h
            ball = find_ball_under_cursor(self.latest_balls, px, py, None, aim_assist_on=True, frame_w=w)
            if ball is None:
                return {"ok": False, "message": "No yellow ball near clicked point"}
            self.locked_id = ball["id"]
            self.lock_source = "manual"
            self.last_known_pos = (float(ball["x"]), float(ball["y"]))
            self.boundary_ctrl.reset()
            self.stable_tracker.reset()
        self._log_event("lock", f"Manually locked onto {ball['id']} @ ({int(ball['x'])}, {int(ball['y'])})")
        return {"ok": True, "locked_id": ball["id"]}

    def unlock_ball(self) -> dict[str, Any]:
        with self._lock:
            prev = self.locked_id
            self.locked_id = None
            self.lock_source = None
            self.last_known_pos = None
            self.boundary_ctrl.reset()
            self.stable_tracker.reset()
        if prev:
            self._log_event("lock", f"Unlocked {prev}")
        return {"ok": True, "unlocked": prev}

    # ── Gimbal & Calibration Commands ───────────────────────────────────────

    def send_gimbal_cmd(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload["t"] = time.time()
        ack = self.servo_sender.send_sync(payload)
        self._ingest_servo_ack(ack)
        ok = bool(ack and ack.get("ok"))
        if not ok:
            self._log_event("error", f"No servo response from {self.pi_host}:{self.pi_servo_port} — click 'Start Pi' first")
        return {"ok": ok, "ack": ack, "message": "" if ok else "Pi servo not responding — click Start Pi first"}

    def jog_gimbal(self, d_pan_deg: float, d_tilt_deg: float) -> dict[str, Any]:
        if self._scan_running:
            self.stop_field_scan(reason="Cancelled by manual jog")
        dp = -float(d_pan_deg) if self.boundary_ctrl.invert_pan else float(d_pan_deg)
        dt = -float(d_tilt_deg) if self.boundary_ctrl.invert_tilt else float(d_tilt_deg)
        res = self.send_gimbal_cmd({"type": "delta", "d_pan_deg": round(dp, 2), "d_tilt_deg": round(dt, 2), "zone": "MANUAL_JOG"})
        self._log_event("gimbal", f"Manual jog d_pan={dp:+.1f}° d_tilt={dt:+.1f}°")
        return res

    def stop_field_scan(self, reason: str = "Stopped field scan") -> dict[str, Any]:
        was_running = self._scan_running
        self._scan_stop.set()
        self._scan_status = ""
        if was_running:
            self._log_event("scan", reason)
        return {"ok": True, "scan_running": False, "was_running": was_running}

    def start_field_scan(
        self,
        pan_step_deg: float = 15.0,
        tilt_look_deg: float = 25.0,
        source: str = "manual",
    ) -> dict[str, Any]:
        """Slowly scan the field in 15-degree pan steps, tilting up/down/level to look around at each stop."""
        if self._scan_running:
            return {"ok": False, "message": "Field scan already in progress", "scan_running": True}
        if self._test_running:
            return {"ok": False, "message": "Calibration sweep in progress", "scan_running": False}

        step = max(5.0, min(30.0, float(pan_step_deg)))
        max_pan = min(60.0, float(self.pan_limit_deg))
        n_steps = max(1, int(max_pan // step))
        pan_stops = [round(-n_steps * step + i * step, 1) for i in range(2 * n_steps + 1)]
        look_tilt = round(min(float(tilt_look_deg), float(self.tilt_limit_deg) * 0.55), 1)

        self._scan_stop.clear()
        self._scan_running = True

        def _move_world(pan_w: float, tilt_w: float, zone: str) -> None:
            hw_pan = -pan_w if self.boundary_ctrl.invert_pan else pan_w
            hw_tilt = -tilt_w if self.boundary_ctrl.invert_tilt else tilt_w
            self.send_gimbal_cmd(
                {
                    "type": "move",
                    "pan_deg": round(hw_pan, 1),
                    "tilt_deg": round(hw_tilt, 1),
                    "zone": zone,
                }
            )

        def _wait(seconds: float) -> bool:
            return self._scan_stop.wait(timeout=max(0.05, seconds))

        def _worker() -> None:
            try:
                self._log_event(
                    "scan",
                    f"Started slow field scan ({source}): pan {pan_stops[0]:+.0f}°..{pan_stops[-1]:+.0f}° "
                    f"in {step:.0f}° steps, tilt ±{look_tilt:.0f}°",
                )
                self.stable_tracker.reset()

                for idx, pan_w in enumerate(pan_stops):
                    if self._scan_stop.is_set():
                        break

                    # 1. Pan to the next 15-degree stop (one servo at a time, tilt level)
                    self._scan_status = f"Pan {pan_w:+.0f}° ({idx + 1}/{len(pan_stops)})"
                    _move_world(pan_w, 0.0, "FIELD_SCAN_PAN")
                    if _wait(1.35 if idx == 0 else 0.85):
                        break

                    # 2. Tilt up, pause to look around
                    self._scan_status = f"Pan {pan_w:+.0f}° · Tilt +{look_tilt:.0f}°"
                    _move_world(pan_w, look_tilt, "FIELD_SCAN_TILT_UP")
                    if _wait(0.95):
                        break

                    # 3. Tilt down, pause to look around
                    self._scan_status = f"Pan {pan_w:+.0f}° · Tilt -{look_tilt:.0f}°"
                    _move_world(pan_w, -look_tilt, "FIELD_SCAN_TILT_DOWN")
                    if _wait(1.15):
                        break

                    # 4. Return tilt to level before advancing to the next 15-degree pan step
                    self._scan_status = f"Pan {pan_w:+.0f}° · Level"
                    _move_world(pan_w, 0.0, "FIELD_SCAN_LEVEL")
                    if _wait(0.80):
                        break

                if not self._scan_stop.is_set():
                    self._scan_status = "Returning to center"
                    _move_world(0.0, 0.0, "FIELD_SCAN_HOME")
                    _wait(1.10)
                    self.send_gimbal_cmd({"type": "detach"})
                    self._log_event("scan", "Completed slow field scan and detached servos")
                else:
                    self.send_gimbal_cmd({"type": "detach"})
            finally:
                self._scan_running = False
                self._scan_status = ""

        threading.Thread(target=_worker, daemon=True, name="gimbal-field-scan").start()
        return {"ok": True, "scan_running": True, "pan_stops": pan_stops, "tilt_look_deg": look_tilt}

    def run_calibration_sweep(self, axis: str = "pan") -> dict[str, Any]:
        if self._test_running:
            return {"ok": False, "message": "Calibration sweep already in progress"}

        def _worker() -> None:
            self._test_running = True
            try:
                self._log_event("calibrate", f"Starting smooth {axis.upper()} calibration sweep...")
                self.send_gimbal_cmd({"type": "center"})
                time.sleep(0.55)
                if axis in ("pan", "both"):
                    step = min(18.0, self.pan_limit_deg * 0.5)
                    self.send_gimbal_cmd({"type": "move", "pan_deg": step, "tilt_deg": 0.0, "zone": "CAL_PAN_POS"})
                    time.sleep(0.65)
                    self.send_gimbal_cmd({"type": "move", "pan_deg": -step, "tilt_deg": 0.0, "zone": "CAL_PAN_NEG"})
                    time.sleep(0.75)
                    self.send_gimbal_cmd({"type": "move", "pan_deg": 0.0, "tilt_deg": 0.0, "zone": "CAL_CENTER"})
                    time.sleep(0.55)
                if axis in ("tilt", "both"):
                    step = min(12.0, self.tilt_limit_deg * 0.5)
                    self.send_gimbal_cmd({"type": "move", "pan_deg": 0.0, "tilt_deg": step, "zone": "CAL_TILT_POS"})
                    time.sleep(0.65)
                    self.send_gimbal_cmd({"type": "move", "pan_deg": 0.0, "tilt_deg": -step, "zone": "CAL_TILT_NEG"})
                    time.sleep(0.75)
                    self.send_gimbal_cmd({"type": "move", "pan_deg": 0.0, "tilt_deg": 0.0, "zone": "CAL_CENTER"})
                    time.sleep(0.50)
                self.send_gimbal_cmd({"type": "detach"})
                self._log_event("calibrate", f"Completed {axis.upper()} calibration sweep and detached servos")
            finally:
                self._test_running = False

        threading.Thread(target=_worker, daemon=True, name="gimbal-cal-sweep").start()
        return {"ok": True, "axis": axis}

    # ── Worker Loops ────────────────────────────────────────────────────────

    def _gesture_loop(self, cap: cv2.VideoCapture, engine: HandGestureEngine) -> None:
        fps_count = 0
        fps_t0 = time.monotonic()
        try:
            while not self._gesture_stop.is_set():
                ok, raw = cap.read()
                if not ok or raw is None:
                    time.sleep(0.02)
                    continue

                now_m = time.monotonic()
                w, h = self.latest_frame_size
                res = engine.process_frame(
                    raw,
                    target_w=w,
                    target_h=h,
                    now_mono=now_m,
                    render_preview=True,
                    locked_id=self.locked_id,
                )

                trig_txt = ""
                trig_until = 0.0
                if res.get("scan_trigger") is not None:
                    gesture_name = res["scan_trigger"]
                    if self._scan_running:
                        trig_txt = "SCAN CANCELLED (OPEN-CLOSE x3)"
                        trig_until = now_m + 2.0
                        self.stop_field_scan(reason="Cancelled field scan via open-close x3 gesture")
                    else:
                        trig_txt = "FIELD SCAN STARTED (OPEN-CLOSE x3)"
                        trig_until = now_m + 2.2
                        self._log_event(
                            "gesture",
                            "Open-Close x3 gesture -> starting 15° pan + tilt field scan",
                            {"gesture": gesture_name, "locked_id": self.locked_id},
                        )
                        self.start_field_scan(source="gesture")

                with self._gesture_lock:
                    prev_txt = self._gesture_state.get("last_trigger_text", "")
                    prev_until = self._gesture_state.get("last_trigger_until", 0.0)
                    self._gesture_state = {
                        "left_detected": res["left_detected"],
                        "right_detected": res["right_detected"],
                        "pointer_active": res["pointer_active"],
                        "index_only_active": False,
                        "scan_pulse_steps": res.get("scan_pulse_steps", 0),
                        "scan_pulse_cycles": res.get("scan_pulse_cycles", 0),
                        "scan_pulse_progress": res.get("scan_pulse_progress", 0.0),
                        "cursor_pt": res["cursor_pt"],
                        "right_fist_latched": res["right_fist_latched"],
                        "last_trigger_text": trig_txt if trig_txt else prev_txt,
                        "last_trigger_until": trig_until if trig_until else prev_until,
                    }

                if res["frame"] is not None:
                    self.gesture_slot.put(_encode_jpeg(res["frame"], quality=78))

                fps_count += 1
                if now_m - fps_t0 >= 1.0:
                    self.gesture_fps = fps_count / (now_m - fps_t0)
                    fps_count = 0
                    fps_t0 = now_m
        finally:
            cap.release()
            engine.close()

    def _pi_loop(self) -> None:
        last_seq = 0
        fps_count = 0
        fps_t0 = time.monotonic()

        while not self._stream_stop.is_set():
            reader = self._stream_reader
            if reader is None:
                break

            pkt = reader.wait_next(last_seq, timeout=0.25)
            now_mono = time.monotonic()

            if pkt is None:
                if not reader.connected:
                    self.pi_slot.put(
                        _make_placeholder(
                            960,
                            540,
                            f"WAITING FOR PI ({self.pi_host}:{self.pi_stream_port})",
                            reader.last_error or "Start cam_stream.py on Raspberry Pi or click 'Deploy & Boot Pi'",
                            accent=(245, 158, 11),
                        )
                    )
                continue

            last_seq = pkt.seq
            self.pan_deg = pkt.pan_deg
            self.tilt_deg = pkt.tilt_deg

            arr = np.frombuffer(pkt.jpeg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            if self.flip_180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)

            fh, fw = frame.shape[:2]
            self.latest_frame_size = (fw, fh)

            # 1. Pure yellow-shade isolation (everything else black, zero YOLO overhead)
            detections, isolated_yellow, mask = self.detector.detect_and_isolate(
                frame, timestamp_seconds=now_mono
            )
            by_id = {d["id"]: d for d in detections}

            # 2. Read current hand gesture state
            with self._gesture_lock:
                g = dict(self._gesture_state)
            pointer_active = bool(self.gesture_active and g["pointer_active"] and g["cursor_pt"] is not None)
            cursor_pt = g["cursor_pt"]
            right_fist_latched = bool(self.gesture_active and g["right_fist_latched"])

            # 3. Hover + Lock / Unlock state machine
            hovered_ball = None
            with self._lock:
                self.latest_balls = detections

                if self.locked_id is None and pointer_active and cursor_pt is not None:
                    hovered_ball = find_ball_under_cursor(
                        detections,
                        cursor_pt[0],
                        cursor_pt[1],
                        self.hover_id,
                        self.aim_assist_on,
                        frame_w=fw,
                    )
                    self.hover_id = hovered_ball["id"] if hovered_ball is not None else None
                elif not pointer_active:
                    self.hover_id = None

                if self.locked_id is None:
                    if right_fist_latched and hovered_ball is not None:
                        self.locked_id = hovered_ball["id"]
                        self.lock_source = "gesture"
                        self.last_known_pos = (float(hovered_ball["x"]), float(hovered_ball["y"]))
                        self.boundary_ctrl.reset()
                        self.stable_tracker.reset()
                        self._log_event(
                            "lock",
                            f"Gesture locked onto {self.locked_id} @ ({int(hovered_ball['x'])}, {int(hovered_ball['y'])})",
                        )
                else:
                    if self.lock_source == "gesture" and self.gesture_active and not right_fist_latched:
                        prev_id = self.locked_id
                        self.locked_id = None
                        self.lock_source = None
                        self.last_known_pos = None
                        self.boundary_ctrl.reset()
                        self.stable_tracker.reset()
                        self._log_event("lock", f"Unlocked {prev_id} (right fist opened)")

                locked_ball = (
                    resolve_locked_ball(detections, by_id, self.locked_id, self.last_known_pos, "YELLOW", frame_w=fw)
                    if self.locked_id is not None
                    else None
                )
                if locked_ball is not None:
                    self.locked_id = locked_ball["id"]
                    self.last_known_pos = (float(locked_ball["x"]), float(locked_ball["y"]))

                # 4. Pure deadband tracking: NO BALL = NO MOVEMENT; confirm 5 frames; inside deadband =
                #    NO MOVEMENT; outside 3 frames = smooth correction until inner 80%; ball gone = stop & stay.
                move_cmd = None
                if self.exit_track_enabled and not self._test_running and not self._scan_running:
                    if self.locked_id is not None:
                        freshly_seen = locked_ball is not None and not locked_ball.get("coasting", False)
                        feed_balls = [locked_ball] if freshly_seen and locked_ball is not None else []
                    else:
                        feed_balls = [b for b in detections if not b.get("coasting", False)]

                    move_cmd = self.stable_tracker.update(
                        balls=feed_balls,
                        frame_w=fw,
                        frame_h=fh,
                        now=now_mono,
                        pan_deg=self.pan_deg,
                        tilt_deg=self.tilt_deg,
                    )
                    if move_cmd is not None:
                        self._log_event(
                            "gimbal",
                            move_cmd.reason,
                            {
                                "state": move_cmd.state.value,
                                "axis": move_cmd.axis,
                                "d_pan_deg": move_cmd.d_pan_deg,
                                "d_tilt_deg": move_cmd.d_tilt_deg,
                            },
                        )
                else:
                    self.stable_tracker.reset()

                tracker_snap = self.stable_tracker.snapshot()
                cur_locked_id = self.locked_id

            # 5. Display ONLY the yellow shades on a pure black background (no bounding boxes/circles around the ball)
            #    (If user toggles Yellow Mask button, optionally blend faint original frame underneath for orientation)
            if self.show_mask:
                vis = cv2.addWeighted(frame, 0.25, isolated_yellow, 0.90, 0)
            else:
                vis = isolated_yellow

            # Subtle pan-only deadband lines & bottom status badge (no ball boxes/circles/markers)
            vis = draw_tracker_overlay(vis, tracker_snap, copy=False, show_ball_marker=False)

            # Draw Left-Hand Pointer crosshair on Pi feed
            if pointer_active and cursor_pt is not None:
                if locked_ball is not None:
                    tx, ty = float(locked_ball["x"]), float(locked_ball["y"])
                    p_col = (60, 255, 110)
                elif hovered_ball is not None and self.aim_assist_on:
                    tx, ty = float(hovered_ball["x"]), float(hovered_ball["y"])
                    p_col = (0, 235, 255)
                else:
                    tx, ty = float(cursor_pt[0]), float(cursor_pt[1])
                    p_col = (255, 220, 0)

                if self.snap_pt is None:
                    self.snap_pt = [tx, ty]
                else:
                    self.snap_pt[0] += (tx - self.snap_pt[0]) * 0.42
                    self.snap_pt[1] += (ty - self.snap_pt[1]) * 0.42

                sx, sy = int(self.snap_pt[0]), int(self.snap_pt[1])
                cv2.circle(vis, (sx, sy), 16, p_col, 2, cv2.LINE_AA)
                cv2.circle(vis, (sx, sy), 4, p_col, -1, cv2.LINE_AA)
                cv2.line(vis, (sx - 26, sy), (sx - 10, sy), p_col, 2, cv2.LINE_AA)
                cv2.line(vis, (sx + 10, sy), (sx + 26, sy), p_col, 2, cv2.LINE_AA)
                cv2.line(vis, (sx, sy - 26), (sx, sy - 10), p_col, 2, cv2.LINE_AA)
                cv2.line(vis, (sx, sy + 10), (sx, sy + 26), p_col, 2, cv2.LINE_AA)

            # Top HUD bar on video (monochrome steel-blue accent)
            trig_active = now_mono < g.get("last_trigger_until", 0.0) and g.get("last_trigger_text")
            if self._scan_running:
                top_txt = f"FIELD SCAN: {self._scan_status or 'Scanning'} | Balls: {len(detections)} | Pan {self.pan_deg:+.1f} deg  Tilt {self.tilt_deg:+.1f} deg"
            elif trig_active:
                top_txt = f"GESTURE: {g['last_trigger_text']} | Balls: {len(detections)} | Pan {self.pan_deg:+.1f} deg  Tilt {self.tilt_deg:+.1f} deg"
            else:
                lock_txt = f"LOCKED: {cur_locked_id}" if cur_locked_id else "AUTO PAN-ONLY"
                top_txt = (
                    f"YELLOW MASK | Targets: {len(detections)} | {lock_txt} | Pan {self.pan_deg:+.1f} deg"
                )
            cv2.rectangle(vis, (0, 0), (fw, 38), (12, 14, 18), -1)
            cv2.putText(
                vis,
                top_txt,
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (222, 168, 78) if (cur_locked_id or trig_active or self._scan_running) else (210, 218, 228),
                2,
                cv2.LINE_AA,
            )

            # Low-latency JPEG encoding (at 640x368 black-masked stream is only ~4-6 KB/frame!)
            if fw > 640:
                vis = cv2.resize(vis, (640, int(round(fh * (640.0 / fw)))), interpolation=cv2.INTER_LINEAR)
            self.pi_slot.put(_encode_jpeg(vis, quality=60))

            fps_count += 1
            if now_mono - fps_t0 >= 1.0:
                self.pi_fps = fps_count / (now_mono - fps_t0)
                fps_count = 0
                fps_t0 = now_mono

    def snapshot(self) -> dict[str, Any]:
        tracker_snap = self.stable_tracker.snapshot()
        fw, fh = self.latest_frame_size
        pan_world = tracker_snap.pan_deg
        tilt_world = tracker_snap.tilt_deg
        ball_diam_m = float(self.cfg.ball_diameter_m)
        fov_h = float(self.tracker_cfg.fov_h_deg)

        with self._lock:
            balls_summary = []
            for b in self.latest_balls[:6]:
                p3d = estimate_ball_3d(
                    b["x"],
                    b["y"],
                    b["r"],
                    fw,
                    fh,
                    ball_diameter_m=ball_diam_m,
                    fov_h_deg=fov_h,
                    pan_deg=pan_world,
                    tilt_deg=tilt_world,
                )
                balls_summary.append(
                    {
                        "id": b["id"],
                        "x": round(b["x"], 1),
                        "y": round(b["y"], 1),
                        "r": round(b["r"], 1),
                        "circularity": b.get("circularity", 0.0),
                        "x_m": p3d["x_m"],
                        "y_m": p3d["y_m"],
                        "z_m": p3d["z_m"],
                        "depth_m": p3d["depth_m"],
                    }
                )
            locked_id = self.locked_id
            lock_source = self.lock_source
            hover_id = self.hover_id

        with self._gesture_lock:
            g = dict(self._gesture_state)

        return {
            "server_ts_ms": round(time.time() * 1000.0, 1),
            "ball_diameter_cm": round(ball_diam_m * 100.0, 1),
            "stream_active": self.stream_active,
            "pi_connected": bool(self._stream_reader.connected) if self._stream_reader is not None else False,
            "pi_host": self.pi_host,
            "pi_fps": round(self.pi_fps, 1),
            "pi_hw_rotate_180": self.pi_hw_rotate_180,
            "flip_180": self.flip_180,
            "show_mask": self.show_mask,
            "gesture_active": self.gesture_active,
            "gesture_fps": round(self.gesture_fps, 1),
            "webcam_index": self.webcam_index,
            "aim_assist_on": self.aim_assist_on,
            "exit_track_enabled": self.exit_track_enabled,
            "locked_id": locked_id,
            "lock_source": lock_source,
            "hover_id": hover_id,
            "balls": balls_summary,
            "tracker": {
                "state": tracker_snap.state.value,
                "pan_deg": tracker_snap.pan_deg,
                "tilt_deg": tracker_snap.tilt_deg,
                "confirm_count": tracker_snap.confirm_count,
                "confirm_target": tracker_snap.confirm_target,
                "pan_outside_frames": tracker_snap.pan_outside_frames,
                "tilt_outside_frames": tracker_snap.tilt_outside_frames,
                "last_reason": tracker_snap.last_reason,
            },
            "gesture": {
                "left_detected": g["left_detected"],
                "right_detected": g["right_detected"],
                "index_only": g["index_only_active"],
                "scan_pulse_steps": g.get("scan_pulse_steps", 0),
                "scan_pulse_cycles": g.get("scan_pulse_cycles", 0),
                "scan_pulse_progress": g.get("scan_pulse_progress", 0.0),
                "right_fist": g["right_fist_latched"],
            },
            "gimbal": {
                "pan_deg": round(self.pan_deg, 1),
                "tilt_deg": round(self.tilt_deg, 1),
                "pan_offset_deg": round(self.pan_offset_deg, 1),
                "tilt_offset_deg": round(self.tilt_offset_deg, 1),
                "pan_limit_deg": round(self.pan_limit_deg, 1),
                "tilt_limit_deg": round(self.tilt_limit_deg, 1),
                "slew_deg_per_sec": round(self.slew_deg_per_sec, 1),
                "exit_pan_step_deg": round(self.boundary_ctrl.pan_step_deg, 1),
                "exit_tilt_step_deg": round(self.boundary_ctrl.tilt_step_deg, 1),
                "invert_pan": self.boundary_ctrl.invert_pan,
                "invert_tilt": self.boundary_ctrl.invert_tilt,
                "backend": self.servo_backend,
                "pwm_driver": self.pwm_driver,
                "pan_attached": self.pan_attached,
                "tilt_attached": self.tilt_attached,
                "test_running": self._test_running,
                "scan_running": self._scan_running,
                "scan_status": self._scan_status,
            },
            "detector": {
                "h_min": self.detector.hsv_lower[0],
                "h_max": self.detector.hsv_upper[0],
                "s_min": self.detector.hsv_lower[1],
                "v_min": self.detector.hsv_lower[2],
                "min_circularity": self.detector.min_circularity,
                "min_solidity": self.detector.min_solidity,
                "min_area_px": self.detector.min_area_px,
                "confirm_frames": self.detector.confirm_frames,
            },
            "events": list(self.events)[:18],
            "last_error": self.last_error,
        }

    def shutdown(self) -> None:
        self.stop_field_scan(reason="Shutdown")
        self.stop_gesture()
        self.stop_stream()
        self.detector.close()
        self.servo_sender.close()


# ── Pydantic Request Models ─────────────────────────────────────────────────


class GestureStartReq(BaseModel):
    webcam_index: int | None = None


class LockPointReq(BaseModel):
    nx: float
    ny: float


class JogReq(BaseModel):
    d_pan_deg: float = 0.0
    d_tilt_deg: float = 0.0


class TestSweepReq(BaseModel):
    axis: str = "pan"


class GimbalCalibrateReq(BaseModel):
    invert_pan: bool | None = None
    invert_tilt: bool | None = None
    pan_limit_deg: float | None = None
    tilt_limit_deg: float | None = None
    slew_deg_per_sec: float | None = None
    exit_pan_step_deg: float | None = None
    exit_tilt_step_deg: float | None = None
    exit_track_enabled: bool | None = None


class DetectorTuneReq(BaseModel):
    h_min: int | None = None
    h_max: int | None = None
    s_min: int | None = None
    v_min: int | None = None
    min_circularity: float | None = None
    min_solidity: float | None = None
    min_area_px: float | None = None
    confirm_frames: int | None = None
    show_mask: bool | None = None
    flip_180: bool | None = None
    aim_assist_on: bool | None = None
    reset_defaults: bool = False


# ── FastAPI Application Factory ─────────────────────────────────────────────


def _mjpeg_stream(slot: FrameSlot):
    async def gen():
        jpeg, seq = slot.get_current()
        yield (
            b"--FRAME\r\nContent-Type: image/jpeg\r\n"
            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
            + jpeg
            + b"\r\n"
        )
        last_seq = seq
        while True:
            jpeg, seq = await asyncio.to_thread(slot.wait_next, last_seq, 0.5)
            if seq == last_seq:
                continue
            last_seq = seq
            yield (
                b"--FRAME\r\nContent-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                + jpeg
                + b"\r\n"
            )

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=FRAME",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def create_app(pi_host: str = "pihost.local", webcam_index: int = -1) -> FastAPI:
    rt = RealtimeDashboardRuntime(pi_host=pi_host, webcam_index=webcam_index)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            rt.shutdown()

    app = FastAPI(title="Taurus Real-Time Tracking & Gimbal Dashboard", lifespan=lifespan)
    app.state.rt = rt
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> FileResponse:
        return FileResponse(DASHBOARD_HTML)

    @app.get("/pi_feed")
    async def pi_feed() -> StreamingResponse:
        return _mjpeg_stream(rt.pi_slot)

    @app.get("/gesture_feed")
    async def gesture_feed() -> StreamingResponse:
        return _mjpeg_stream(rt.gesture_slot)

    @app.get("/api/state")
    async def api_state() -> dict[str, Any]:
        return rt.snapshot()

    # Stream Start / Stop
    @app.post("/api/stream/start")
    async def api_stream_start() -> dict[str, Any]:
        return await asyncio.to_thread(rt.start_stream)

    @app.post("/api/stream/stop")
    async def api_stream_stop() -> dict[str, Any]:
        return await asyncio.to_thread(rt.stop_stream)

    # Full Raspberry Pi Node Control (Start Pi / Stop Pi directly from Dashboard)
    @app.post("/api/pi/start")
    async def api_pi_start() -> dict[str, Any]:
        def _start_pi():
            from scripts import pi_ctl

            rc = pi_ctl.cmd_start("gpio")
            if rc != 0:
                raise RuntimeError("Failed to start Raspberry Pi camera & servo service via SSH")
            rt._log_event("stream", "Started Raspberry Pi camera & anti-jitter servo service")
            return rt.start_stream()

        try:
            return await asyncio.to_thread(_start_pi)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/pi/stop")
    async def api_pi_stop() -> dict[str, Any]:
        def _stop_pi():
            rt.stop_stream()
            from scripts import pi_ctl

            rc = pi_ctl.cmd_stop()
            rt._log_event("stream", "Stopped Raspberry Pi camera & servo service")
            return {"ok": rc == 0, "stream_active": False}

        try:
            return await asyncio.to_thread(_stop_pi)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    # Gesture Enable / Stop
    @app.post("/api/gesture/enable")
    async def api_gesture_enable(req: GestureStartReq = GestureStartReq()) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(rt.enable_gesture, req.webcam_index)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/gesture/stop")
    async def api_gesture_stop() -> dict[str, Any]:
        return await asyncio.to_thread(rt.stop_gesture)

    # Manual Lock / Unlock
    @app.post("/api/lock_point")
    async def api_lock_point(req: LockPointReq) -> dict[str, Any]:
        return rt.lock_at_normalized_point(req.nx, req.ny)

    @app.post("/api/unlock")
    async def api_unlock() -> dict[str, Any]:
        return rt.unlock_ball()

    # Gimbal & Calibration
    @app.post("/api/gimbal/jog")
    async def api_gimbal_jog(req: JogReq) -> dict[str, Any]:
        return await asyncio.to_thread(rt.jog_gimbal, req.d_pan_deg, req.d_tilt_deg)

    @app.post("/api/gimbal/center")
    async def api_gimbal_center() -> dict[str, Any]:
        if rt._scan_running:
            rt.stop_field_scan(reason="Cancelled by HOME center")
        rt._log_event("gimbal", "Centering gimbal to (0°, 0°)")
        return await asyncio.to_thread(rt.send_gimbal_cmd, {"type": "center"})

    @app.post("/api/gimbal/set_zero")
    async def api_gimbal_set_zero() -> dict[str, Any]:
        res = await asyncio.to_thread(rt.send_gimbal_cmd, {"type": "set_zero"})
        rt._log_event("calibrate", f"Saved current angle as zero center (trim pan={rt.pan_offset_deg:+.1f}°, tilt={rt.tilt_offset_deg:+.1f}°)")
        return res

    @app.post("/api/gimbal/detach")
    async def api_gimbal_detach() -> dict[str, Any]:
        if rt._scan_running:
            rt.stop_field_scan(reason="Cancelled by Relax/Detach")
        rt._log_event("gimbal", "Detached/relaxed servos (PWM off)")
        return await asyncio.to_thread(rt.send_gimbal_cmd, {"type": "detach"})

    @app.post("/api/gimbal/test")
    async def api_gimbal_test(req: TestSweepReq) -> dict[str, Any]:
        return rt.run_calibration_sweep(req.axis)

    @app.post("/api/gimbal/scan/start")
    async def api_gimbal_scan_start() -> dict[str, Any]:
        return rt.start_field_scan(source="button")

    @app.post("/api/gimbal/scan/stop")
    async def api_gimbal_scan_stop() -> dict[str, Any]:
        return rt.stop_field_scan(reason="Stopped field scan from dashboard")

    @app.post("/api/gimbal/calibrate")
    async def api_gimbal_calibrate(req: GimbalCalibrateReq) -> dict[str, Any]:
        if req.invert_pan is not None:
            rt.boundary_ctrl.invert_pan = bool(req.invert_pan)
            rt.tracker_cfg.invert_pan = bool(req.invert_pan)
        if req.invert_tilt is not None:
            rt.boundary_ctrl.invert_tilt = bool(req.invert_tilt)
            rt.tracker_cfg.invert_tilt = bool(req.invert_tilt)
        if req.exit_pan_step_deg is not None:
            rt.boundary_ctrl.pan_step_deg = max(4.0, min(35.0, float(req.exit_pan_step_deg)))
        if req.exit_tilt_step_deg is not None:
            rt.boundary_ctrl.tilt_step_deg = max(4.0, min(28.0, float(req.exit_tilt_step_deg)))
        if req.exit_track_enabled is not None:
            rt.exit_track_enabled = bool(req.exit_track_enabled)
            if not rt.exit_track_enabled:
                rt.boundary_ctrl.reset()
                rt.stable_tracker.reset()

        pi_payload: dict[str, Any] = {
            "type": "calibrate",
            "pan_limits": [-90.0, 90.0],
            "tilt_limits": [-90.0, 90.0],
        }
        send_to_pi = False
        if req.pan_limit_deg is not None:
            rt.pan_limit_deg = max(15.0, min(90.0, float(req.pan_limit_deg)))
            pi_payload["pan_limits"] = [-rt.pan_limit_deg, rt.pan_limit_deg]
            send_to_pi = True
        if req.tilt_limit_deg is not None:
            rt.tilt_limit_deg = max(15.0, min(90.0, float(req.tilt_limit_deg)))
            pi_payload["tilt_limits"] = [-rt.tilt_limit_deg, rt.tilt_limit_deg]
            send_to_pi = True
        if req.slew_deg_per_sec is not None:
            rt.slew_deg_per_sec = max(30.0, min(220.0, float(req.slew_deg_per_sec)))
            pi_payload["slew_deg_per_sec"] = rt.slew_deg_per_sec
            send_to_pi = True

        ack = await asyncio.to_thread(rt.send_gimbal_cmd, pi_payload) if send_to_pi else None
        rt._log_event("calibrate", "Updated pan-tilt calibration settings")
        return {"ok": True, "ack": ack, "state": rt.snapshot()}

    # Detector & View Tuning
    @app.post("/api/detector/tune")
    async def api_detector_tune(req: DetectorTuneReq) -> dict[str, Any]:
        if req.reset_defaults:
            rt.detector.hsv_lower = (21, 115, 100)
            rt.detector.hsv_upper = (44, 255, 255)
            rt.detector.min_circularity = 0.60
            rt.detector.min_solidity = 0.80
            rt.detector.min_area_px = 220.0
            rt.detector.confirm_frames = 1
            rt.detector.reset_tracks()
            rt._log_event("detector", "Reset neon-yellow spherical mask isolator to defaults")
        else:
            h_min = req.h_min if req.h_min is not None else rt.detector.hsv_lower[0]
            s_min = req.s_min if req.s_min is not None else rt.detector.hsv_lower[1]
            v_min = req.v_min if req.v_min is not None else rt.detector.hsv_lower[2]
            h_max = req.h_max if req.h_max is not None else rt.detector.hsv_upper[0]
            rt.detector.hsv_lower = (int(h_min), int(s_min), int(v_min))
            rt.detector.hsv_upper = (int(h_max), 255, 255)
            if req.min_circularity is not None:
                rt.detector.min_circularity = max(0.45, min(0.92, float(req.min_circularity)))
            if req.min_solidity is not None:
                rt.detector.min_solidity = max(0.65, min(0.96, float(req.min_solidity)))
            if req.min_area_px is not None:
                rt.detector.min_area_px = max(80.0, min(2500.0, float(req.min_area_px)))
            if req.confirm_frames is not None:
                rt.detector.confirm_frames = max(1, min(8, int(req.confirm_frames)))
        if req.show_mask is not None:
            rt.show_mask = bool(req.show_mask)
        if req.flip_180 is not None:
            rt.flip_180 = bool(req.flip_180)
        if req.aim_assist_on is not None:
            rt.aim_assist_on = bool(req.aim_assist_on)
        return {"ok": True, "state": rt.snapshot()}

    @app.websocket("/ws")
    async def ws_state(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                await ws.send_text(json.dumps(rt.snapshot()))
                await asyncio.sleep(0.06)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Taurus Real-Time Tracking & Gimbal Control Dashboard")
    parser.add_argument("--pi-host", default=os.getenv("TAURUS_PI_HOST", "pihost.local"))
    parser.add_argument("--webcam-index", type=int, default=-1, help="-1 auto-detects live laptop webcam")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    app = create_app(pi_host=args.pi_host, webcam_index=args.webcam_index)
    print(f"[Taurus Real-Time Dashboard] http://{args.host}:{args.port} (Pi={args.pi_host})", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
