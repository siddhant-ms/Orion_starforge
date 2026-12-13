"""Taurus Host PC Vision, 3D Pinhole Projection, Servo Trigger & FastAPI Dashboard Server.

Architecture (Split Pi + Host):
  - Raspberry Pi (pihost.local): ONLY records hardware MJPEG video (:7123/stream.mjpg)
    and executes pan/tilt servo triggers received over UDP (:7124).
  - Host PC (this server): pulls the latest frame from the Pi (dropping stale frames),
    runs taurus.vision.yellow_detector.YellowBallDetector + draw_detections, projects
    detected 3-inch yellow balls into 3D camera coordinates (X, Y, Z), computes PD
    pan/tilt tracking triggers and sends them back to the Pi, and serves:
      GET /            -> Split-screen Live MJPEG + Three.js 3D FPV viewer
      GET /video_feed  -> Latest-frame-wins annotated MJPEG stream
      WS  /ws          -> Low-latency WebSocket {t, balls, servo, ...}

Usage:
  .venv\\Scripts\\python.exe -m backend.live_3d_server --pi-host pihost.local
  .venv\\Scripts\\python.exe -m backend.live_3d_server --source mock
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import math
import os
import socket
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

# Ensure project root is importable when launched as a script or module
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from taurus.config import ProvisionalConfig, provisional_config
from taurus.vision.visualization import draw_detections
from taurus.vision.yellow_detector import YellowBallDetector

VIEWER_HTML_PATH = Path(__file__).resolve().parent / "fpv_viewer.html"


# ── Latest-frame-wins buffers & receivers ───────────────────────────────────


class LatestSlot:
    """Single-slot condition-notified buffer where the newest payload always wins."""

    def __init__(self) -> None:
        self.data: Any = None
        self.seq: int = 0
        self.ts: float = 0.0
        self.cond = threading.Condition()

    def put(self, data: Any, ts: float | None = None) -> int:
        now = time.time() if ts is None else ts
        with self.cond:
            self.data = data
            self.seq += 1
            self.ts = now
            self.cond.notify_all()
            return self.seq

    def wait_next(self, last_seq: int, timeout: float = 0.5) -> tuple[Any, int, float]:
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.data, self.seq, self.ts


class PiMjpegReceiver(threading.Thread):
    """Pulls raw MJPEG from the Raspberry Pi edge node with latest-frame-wins semantics."""

    def __init__(self, host: str, port: int, slot: LatestSlot, path: str = "/stream.mjpg") -> None:
        super().__init__(daemon=True, name="pi-mjpeg-receiver")
        self.host = host
        self.port = port
        self.path = path
        self.slot = slot
        self.connected = False
        self.last_error: str | None = None
        self.capture_fps: float = 0.0
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        fps_count = 0
        fps_t0 = time.monotonic()

        while not self._stop.is_set():
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=4.0)
                conn.connect()
                if conn.sock is not None:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    conn.sock.settimeout(4.0)
                conn.request("GET", self.path, headers={"Connection": "close"})
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"Pi stream HTTP {resp.status} {resp.reason}")

                self.connected = True
                self.last_error = None
                buf = bytearray()

                while not self._stop.is_set():
                    chunk = resp.read(32768)
                    if not chunk:
                        raise ConnectionError("Pi MJPEG stream closed")
                    buf.extend(chunk)

                    # Extract the latest complete JPEG frame(s), skipping stale frames if multiple arrived
                    latest_jpeg: bytes | None = None
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi == -1:
                            if len(buf) > 2:
                                del buf[:-2]
                            break
                        if soi > 0:
                            del buf[:soi]
                        eoi = buf.find(b"\xff\xd9", 2)
                        if eoi == -1:
                            # Guard against runaway corrupted buffer
                            if len(buf) > 2_000_000:
                                buf.clear()
                            break
                        latest_jpeg = bytes(buf[: eoi + 2])
                        del buf[: eoi + 2]

                    if latest_jpeg is not None:
                        self.slot.put(latest_jpeg, time.time())
                        fps_count += 1
                        now_m = time.monotonic()
                        if now_m - fps_t0 >= 1.0:
                            self.capture_fps = fps_count / (now_m - fps_t0)
                            fps_count = 0
                            fps_t0 = now_m
            except Exception as exc:
                self.connected = False
                self.last_error = str(exc)
                self.capture_fps = 0.0
                time.sleep(0.5)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass


class LocalFrameGenerator(threading.Thread):
    """Fallback frame source for offline testing (`--source mock` or `--source webcam`)."""

    def __init__(self, mode: str, width: int, height: int, fps: int, slot: LatestSlot) -> None:
        super().__init__(daemon=True, name=f"local-source-{mode}")
        self.mode = mode
        self.width = width
        self.height = height
        self.fps = max(1, fps)
        self.slot = slot
        self.connected = False
        self.last_error: str | None = None
        self.capture_fps: float = 0.0
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        if self.mode == "webcam":
            self._run_webcam()
        else:
            self._run_mock()

    def _run_webcam(self) -> None:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not cap.isOpened():
            self.last_error = "Could not open local webcam (index 0)"
            return
        self.connected = True
        fps_count = 0
        fps_t0 = time.monotonic()
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok_enc:
                    self.slot.put(buf.tobytes(), time.time())
                    fps_count += 1
                    now_m = time.monotonic()
                    if now_m - fps_t0 >= 1.0:
                        self.capture_fps = fps_count / (now_m - fps_t0)
                        fps_count = 0
                        fps_t0 = now_m
        finally:
            cap.release()
            self.connected = False

    def _run_mock(self) -> None:
        self.connected = True
        period = 1.0 / self.fps
        t_start = time.monotonic()
        cfg = provisional_config()
        focal = cfg.focal_px_for_width(self.width)
        ball_d = cfg.ball_diameter_m
        fps_count = 0
        fps_t0 = t_start

        while not self._stop.is_set():
            t0 = time.monotonic()
            elapsed = t0 - t_start
            frame = np.full((self.height, self.width, 3), (20, 24, 30), dtype=np.uint8)

            # Subtle grid background
            for x in range(0, self.width, 80):
                cv2.line(frame, (x, 0), (x, self.height), (32, 38, 46), 1)
            for y in range(0, self.height, 80):
                cv2.line(frame, (0, y), (self.width, y), (32, 38, 46), 1)

            # Two synthetic 3-inch yellow balls moving smoothly in 3D space
            sim_balls = [
                (0.32 * math.sin(elapsed * 0.9), 0.14 * math.cos(elapsed * 1.1), 1.15 + 0.40 * math.sin(elapsed * 0.55)),
                (-0.45 * math.cos(elapsed * 0.65), -0.10 * math.sin(elapsed * 0.8), 1.85 + 0.35 * math.cos(elapsed * 0.4)),
            ]
            # Draw farthest first
            for bx, by, bz in sorted(sim_balls, key=lambda p: p[2], reverse=True):
                cx = int(round(self.width / 2.0 + (bx * focal) / bz))
                cy = int(round(self.height / 2.0 - (by * focal) / bz))
                r_px = max(8, int(round((focal * ball_d) / (2.0 * bz))))
                # Rich HSV yellow (BGR: high G & R, low B) with simple specular shading
                cv2.circle(frame, (cx, cy), r_px, (15, 225, 245), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx - r_px // 4, cy - r_px // 4), max(2, r_px // 3), (65, 245, 255), -1, cv2.LINE_AA)

            ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok_enc:
                self.slot.put(buf.tobytes(), time.time())
                fps_count += 1
                now_m = time.monotonic()
                if now_m - fps_t0 >= 1.0:
                    self.capture_fps = fps_count / (now_m - fps_t0)
                    fps_count = 0
                    fps_t0 = now_m

            rem = period - (time.monotonic() - t0)
            if rem > 0:
                time.sleep(rem)


# ── Pi Servo UDP Client & Closed-Loop PD Tracker ────────────────────────────


class PiServoClient:
    """Sends low-latency UDP JSON servo trigger commands to the Raspberry Pi."""

    def __init__(self, host: str, port: int, enabled: bool = True) -> None:
        self.host = host
        self.port = port
        self.enabled = enabled
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(0.06)
        self._resolved_ip: str | None = None
        self._last_resolve_ts = 0.0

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

    def send(self, payload: dict) -> dict | None:
        if not self.enabled:
            return None
        ip = self._resolve()
        if ip is None:
            return None
        wire = json.dumps(payload).encode("utf-8")
        with self._lock:
            try:
                self._sock.sendto(wire, (ip, self.port))
                data, _ = self._sock.recvfrom(4096)
                return json.loads(data.decode("utf-8"))
            except (socket.timeout, OSError, ValueError):
                return None

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class GimbalController:
    """Computes pan/tilt servo triggers from ball angular error and dispatches to the Pi."""

    def __init__(self, config: ProvisionalConfig, client: PiServoClient, auto_track: bool = True) -> None:
        self.config = config
        self.client = client
        self._lock = threading.Lock()

        self.auto_track = auto_track
        self.pan_deg = 0.0
        self.tilt_deg = 0.0
        self.target_pan_deg = 0.0
        self.target_tilt_deg = 0.0
        self.pi_backend = "unknown"
        self.pi_ack_ok = False
        self.trigger_count = 0
        self.last_trigger: dict | None = None

        self._prev_yaw_err = 0.0
        self._prev_pitch_err = 0.0
        self._prev_err_ts = 0.0
        self._last_send_ts = 0.0

    def _clamp(self, value: float, limits: tuple[float, float]) -> float:
        return max(limits[0], min(limits[1], float(value)))

    def ping(self) -> dict:
        ack = self.client.send({"type": "ping", "t": time.time()})
        with self._lock:
            if ack and ack.get("ok"):
                self.pan_deg = float(ack.get("pan_deg", self.pan_deg))
                self.tilt_deg = float(ack.get("tilt_deg", self.tilt_deg))
                self.target_pan_deg = self.pan_deg
                self.target_tilt_deg = self.tilt_deg
                self.pi_backend = str(ack.get("backend", self.pi_backend))
                self.pi_ack_ok = True
            else:
                self.pi_ack_ok = False
            return self.snapshot_unlocked()

    def manual_command(self, cmd_type: str, pan_deg: float | None = None, tilt_deg: float | None = None, d_pan_deg: float = 0.0, d_tilt_deg: float = 0.0) -> dict:
        cfg = self.config
        with self._lock:
            if cmd_type == "center":
                self.target_pan_deg = 0.0
                self.target_tilt_deg = 0.0
                payload: dict[str, Any] = {"type": "center", "t": time.time()}
            elif cmd_type == "delta":
                self.target_pan_deg = self._clamp(self.target_pan_deg + d_pan_deg, cfg.pan_limits_deg)
                self.target_tilt_deg = self._clamp(self.target_tilt_deg + d_tilt_deg, cfg.tilt_limits_deg)
                payload = {
                    "type": "move",
                    "pan_deg": round(self.target_pan_deg, 2),
                    "tilt_deg": round(self.target_tilt_deg, 2),
                    "d_pan_deg": round(d_pan_deg, 2),
                    "d_tilt_deg": round(d_tilt_deg, 2),
                    "source": "manual",
                    "t": time.time(),
                }
            elif cmd_type == "move":
                if pan_deg is not None:
                    self.target_pan_deg = self._clamp(pan_deg, cfg.pan_limits_deg)
                if tilt_deg is not None:
                    self.target_tilt_deg = self._clamp(tilt_deg, cfg.tilt_limits_deg)
                payload = {
                    "type": "move",
                    "pan_deg": round(self.target_pan_deg, 2),
                    "tilt_deg": round(self.target_tilt_deg, 2),
                    "source": "manual",
                    "t": time.time(),
                }
            else:
                payload = {"type": "ping", "t": time.time()}

        ack = self.client.send(payload)
        with self._lock:
            self._apply_ack_unlocked(payload, ack)
            return self.snapshot_unlocked()

    def update_from_target(self, target: dict | None, now: float) -> dict:
        """Compute PD pan/tilt trigger from primary target angular offset and send to Pi."""
        cfg = self.config
        with self._lock:
            if not self.auto_track or target is None:
                self._prev_err_ts = 0.0
                return self.snapshot_unlocked()

            min_interval = 1.0 / max(1.0, cfg.servo_max_hz)
            if (now - self._last_send_ts) < min_interval:
                return self.snapshot_unlocked()

            yaw_err = float(target["yaw_err"])
            pitch_err = float(target["pitch_err"]) if cfg.enable_tilt_tracking else 0.0

            # Deadband avoids jitter once centered
            if abs(yaw_err) < cfg.deadband_deg and (not cfg.enable_tilt_tracking or abs(pitch_err) < cfg.deadband_deg):
                self._prev_yaw_err = yaw_err
                self._prev_pitch_err = pitch_err
                self._prev_err_ts = now
                return self.snapshot_unlocked()

            dt = (now - self._prev_err_ts) if self._prev_err_ts > 0 else 0.04
            dt = max(0.01, min(0.25, dt))
            d_yaw = (yaw_err - self._prev_yaw_err) / dt if self._prev_err_ts > 0 else 0.0
            d_pitch = (
                (pitch_err - self._prev_pitch_err) / dt
                if (cfg.enable_tilt_tracking and self._prev_err_ts > 0)
                else 0.0
            )

            self._prev_yaw_err = yaw_err
            self._prev_pitch_err = pitch_err
            self._prev_err_ts = now

            step_pan = cfg.kp_pan * yaw_err + cfg.kd_pan * d_yaw
            step_tilt = (cfg.kp_tilt * pitch_err + cfg.kd_tilt * d_pitch) if cfg.enable_tilt_tracking else 0.0

            if cfg.invert_pan:
                step_pan = -step_pan
            if cfg.invert_tilt:
                step_tilt = -step_tilt

            step_pan = max(-cfg.max_step_deg, min(cfg.max_step_deg, step_pan))
            step_tilt = max(-cfg.max_step_deg, min(cfg.max_step_deg, step_tilt)) if cfg.enable_tilt_tracking else 0.0

            if abs(yaw_err) < cfg.deadband_deg:
                step_pan = 0.0
            if not cfg.enable_tilt_tracking or abs(pitch_err) < cfg.deadband_deg:
                step_tilt = 0.0

            new_pan = self._clamp(self.target_pan_deg + step_pan, cfg.pan_limits_deg)
            new_tilt = self._clamp(self.target_tilt_deg + step_tilt, cfg.tilt_limits_deg)

            if abs(new_pan - self.target_pan_deg) < 0.05 and abs(new_tilt - self.target_tilt_deg) < 0.05:
                return self.snapshot_unlocked()

            self.target_pan_deg = new_pan
            self.target_tilt_deg = new_tilt
            self._last_send_ts = now

            payload = {
                "type": "move",
                "pan_deg": round(new_pan, 2),
                "tilt_deg": round(new_tilt, 2),
                "d_pan_deg": round(step_pan, 2),
                "d_tilt_deg": round(step_tilt, 2),
                "target_id": int(target["id"]),
                "source": "auto_track",
                "t": now,
            }

        ack = self.client.send(payload)
        with self._lock:
            self._apply_ack_unlocked(payload, ack)
            return self.snapshot_unlocked()

    def _apply_ack_unlocked(self, payload: dict, ack: dict | None) -> None:
        self.trigger_count += 1
        if ack and ack.get("ok"):
            self.pan_deg = float(ack.get("pan_deg", self.target_pan_deg))
            self.tilt_deg = float(ack.get("tilt_deg", self.target_tilt_deg))
            self.pi_backend = str(ack.get("backend", self.pi_backend))
            self.pi_ack_ok = True
        else:
            # In mock/offline mode, reflect commanded target locally while flagging pi_ack_ok=False
            self.pan_deg = self.target_pan_deg
            self.tilt_deg = self.target_tilt_deg
            self.pi_ack_ok = False
        self.last_trigger = {
            "type": payload.get("type"),
            "pan_deg": round(self.target_pan_deg, 2),
            "tilt_deg": round(self.target_tilt_deg, 2),
            "d_pan_deg": payload.get("d_pan_deg", 0.0),
            "d_tilt_deg": payload.get("d_tilt_deg", 0.0),
            "target_id": payload.get("target_id"),
            "source": payload.get("source", "manual"),
            "ack_ok": self.pi_ack_ok,
            "t": payload.get("t", time.time()),
        }

    def update_config(self, updates: dict) -> dict:
        cfg = self.config
        with self._lock:
            if "auto_track" in updates and updates["auto_track"] is not None:
                self.auto_track = bool(updates["auto_track"])
            if "invert_pan" in updates and updates["invert_pan"] is not None:
                cfg.invert_pan = bool(updates["invert_pan"])
            if "invert_tilt" in updates and updates["invert_tilt"] is not None:
                cfg.invert_tilt = bool(updates["invert_tilt"])
            if "deadband_deg" in updates and updates["deadband_deg"] is not None:
                cfg.deadband_deg = max(0.0, min(20.0, float(updates["deadband_deg"])))
            if "kp" in updates and updates["kp"] is not None:
                kp = max(0.05, min(2.0, float(updates["kp"])))
                cfg.kp_pan = kp
                cfg.kp_tilt = kp
            if "kd" in updates and updates["kd"] is not None:
                kd = max(0.0, min(1.0, float(updates["kd"])))
                cfg.kd_pan = kd
                cfg.kd_tilt = kd
            return self.snapshot_unlocked()

    def snapshot_unlocked(self) -> dict:
        cfg = self.config
        return {
            "pan_deg": round(self.pan_deg, 2),
            "tilt_deg": round(self.tilt_deg, 2),
            "target_pan_deg": round(self.target_pan_deg, 2),
            "target_tilt_deg": round(self.target_tilt_deg, 2),
            "auto_track": self.auto_track,
            "invert_pan": cfg.invert_pan,
            "invert_tilt": cfg.invert_tilt,
            "deadband_deg": cfg.deadband_deg,
            "kp": cfg.kp_pan,
            "kd": cfg.kd_pan,
            "pan_limits": list(cfg.pan_limits_deg),
            "tilt_limits": list(cfg.tilt_limits_deg),
            "pi_backend": self.pi_backend,
            "pi_ack_ok": self.pi_ack_ok,
            "trigger_count": self.trigger_count,
            "last_trigger": self.last_trigger,
        }

    def snapshot(self) -> dict:
        with self._lock:
            return self.snapshot_unlocked()


# ── Vision & 3D Projection Pipeline ─────────────────────────────────────────


class WebSocketHub:
    """Tracks active browser WebSocket clients and broadcasts latest JSON without blocking."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def register(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def unregister(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    def broadcast_threadsafe(self, text: str) -> None:
        if self._loop is None or not self._clients:
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(text), self._loop)

    async def _broadcast(self, text: str) -> None:
        if not self._clients:
            return
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await asyncio.wait_for(ws.send_text(text), timeout=0.25)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)


def make_status_jpeg(title: str, subtitle: str, width: int = 1280, height: int = 720) -> bytes:
    """Generate a dark placeholder JPEG frame while waiting for the Pi feed."""
    img = np.full((height, width, 3), (14, 18, 24), dtype=np.uint8)
    cv2.putText(img, title, (56, height // 2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 240, 245), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (56, height // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 160, 180), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else b""


class TaurusRuntime:
    """Coordinates Pi MJPEG capture, YellowBallDetector, 3D projection, and servo triggers."""

    def __init__(
        self,
        config: ProvisionalConfig,
        source: str = "pi",
        pi_host: str = "pihost.local",
        pi_stream_port: int = 7123,
        pi_servo_port: int = 7124,
        auto_track: bool = True,
    ) -> None:
        self.config = config
        self.source = source
        self.pi_host = pi_host
        self.pi_stream_port = pi_stream_port
        self.pi_servo_port = pi_servo_port

        self.raw_slot = LatestSlot()
        self.annotated_slot = LatestSlot()
        self.ws_hub = WebSocketHub()

        self.detector = YellowBallDetector(config)
        self.servo_client = PiServoClient(pi_host, pi_servo_port, enabled=(source == "pi"))
        self.gimbal = GimbalController(config, self.servo_client, auto_track=auto_track)

        if source == "pi":
            self.receiver: PiMjpegReceiver | LocalFrameGenerator = PiMjpegReceiver(
                pi_host, pi_stream_port, self.raw_slot
            )
        else:
            self.receiver = LocalFrameGenerator(
                source, config.frame_width, config.frame_height, 24, self.raw_slot
            )

        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self.latest_payload: dict[str, Any] = {
            "t": time.time(),
            "fps": 0.0,
            "capture_fps": 0.0,
            "latency_ms": 0.0,
            "frame_w": config.frame_width,
            "frame_h": config.frame_height,
            "focal_px": config.focal_px_for_width(config.frame_width),
            "source": source,
            "pi_host": pi_host,
            "pi_connected": False,
            "primary_id": None,
            "balls": [],
            "servo": self.gimbal.snapshot(),
        }
        self._locked_target_id: int | None = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self.ws_hub.bind_loop(loop)
        if self.source == "pi":
            self.gimbal.ping()
        self.receiver.start()
        self._worker = threading.Thread(target=self._process_loop, daemon=True, name="taurus-vision-worker")
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        self.receiver.stop()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
        self.servo_client.close()

    def get_latest_payload(self) -> dict[str, Any]:
        with self._state_lock:
            return dict(self.latest_payload)

    def calibrate_at_distance(self, distance_m: float) -> dict[str, Any]:
        """Calibrate focal_px using the currently tracked primary ball placed at `distance_m`."""
        with self._state_lock:
            balls = self.latest_payload.get("balls", [])
            primary_id = self.latest_payload.get("primary_id")
            frame_w = int(self.latest_payload.get("frame_w", self.config.frame_width))

        target = next((b for b in balls if b["id"] == primary_id), None) or (balls[0] if balls else None)
        if target is None:
            raise ValueError("No yellow ball currently detected — hold a 3-inch ball in view to calibrate.")
        d_px = 2.0 * float(target["r_px"])
        if d_px <= 1.0:
            raise ValueError("Detected ball radius is too small to calibrate.")

        new_focal_px = (d_px * float(distance_m)) / self.config.ball_diameter_m
        self.config.focal_px_override = round(new_focal_px, 2)
        self.config.base_focal_px_at_640 = round(new_focal_px * (640.0 / float(frame_w)), 2)
        return {
            "ok": True,
            "focal_px": self.config.focal_px_override,
            "base_focal_px_at_640": self.config.base_focal_px_at_640,
            "measured_diameter_px": round(d_px, 2),
            "distance_m": distance_m,
        }

    def set_focal_px(self, focal_px: float | None) -> dict[str, Any]:
        if focal_px is None:
            self.config.focal_px_override = None
        else:
            if focal_px <= 10.0:
                raise ValueError("focal_px must be > 10")
            self.config.focal_px_override = float(focal_px)
        frame_w = int(self.get_latest_payload().get("frame_w", self.config.frame_width))
        return {
            "ok": True,
            "focal_px": round(self.config.focal_px_for_width(frame_w), 2),
        }

    def _project_ball(self, det: Any, frame_w: int, frame_h: int, focal_px: float) -> dict[str, Any]:
        cfg = self.config
        d_px = max(2.0, 2.0 * float(det.radius))
        z = (focal_px * cfg.ball_diameter_m) / d_px
        z = max(cfg.min_depth_m, min(cfg.max_depth_m, z))

        dx_px = float(det.center_x) - (frame_w / 2.0)
        dy_px = float(det.center_y) - (frame_h / 2.0)
        x = (dx_px * z) / focal_px
        y = -(dy_px * z) / focal_px  # Three.js +Y is up; forward is -Z

        yaw_err = math.degrees(math.atan2(dx_px, focal_px))
        pitch_err = math.degrees(math.atan2(-dy_px, focal_px))

        return {
            "id": int(getattr(det, "id", 1)),
            "x": round(x, 4),
            "y": round(y, 4),
            "z": round(z, 4),
            "r": cfg.ball_radius_m,
            "cx": round(float(det.center_x), 1),
            "cy": round(float(det.center_y), 1),
            "r_px": round(float(det.radius), 1),
            "yaw_err": round(yaw_err, 2),
            "pitch_err": round(pitch_err, 2),
        }

    def _select_primary(self, balls: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not balls:
            self._locked_target_id = None
            return None
        if self._locked_target_id is not None:
            for b in balls:
                if b["id"] == self._locked_target_id:
                    return b
        # Default to closest ball (smallest Z / largest pixel radius)
        primary = min(balls, key=lambda b: b["z"])
        self._locked_target_id = int(primary["id"])
        return primary

    def _process_loop(self) -> None:
        last_seq = 0
        proc_fps = 0.0
        proc_count = 0
        fps_t0 = time.monotonic()
        last_placeholder_ts = 0.0

        while not self._stop.is_set():
            raw_jpeg, seq, rx_ts = self.raw_slot.wait_next(last_seq, timeout=0.5)
            now = time.time()

            if seq == last_seq or raw_jpeg is None:
                # Publish offline heartbeat & placeholder frame every ~0.75s
                if now - last_placeholder_ts >= 0.75:
                    last_placeholder_ts = now
                    err = self.receiver.last_error or "Connecting..."
                    placeholder = make_status_jpeg(
                        f"Waiting for Pi feed ({self.pi_host}:{self.pi_stream_port})",
                        f"Status: {err}",
                    )
                    if placeholder:
                        self.annotated_slot.put(placeholder, now)
                    payload = {
                        "t": now,
                        "fps": 0.0,
                        "capture_fps": 0.0,
                        "latency_ms": 0.0,
                        "frame_w": self.config.frame_width,
                        "frame_h": self.config.frame_height,
                        "focal_px": round(self.config.focal_px_for_width(self.config.frame_width), 2),
                        "source": self.source,
                        "pi_host": self.pi_host,
                        "pi_connected": False,
                        "pi_error": err,
                        "primary_id": None,
                        "balls": [],
                        "servo": self.gimbal.snapshot(),
                    }
                    with self._state_lock:
                        self.latest_payload = payload
                    self.ws_hub.broadcast_threadsafe(json.dumps(payload))
                continue

            last_seq = seq
            t_proc_start = time.perf_counter()

            arr = np.frombuffer(raw_jpeg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            frame_h, frame_w = frame.shape[:2]
            focal_px = self.config.focal_px_for_width(frame_w)

            detections = self.detector.detect(frame, now)
            balls = [self._project_ball(det, frame_w, frame_h, focal_px) for det in detections]
            proj_by_id = {b["id"]: b for b in balls}

            primary = self._select_primary(balls)
            primary_id = int(primary["id"]) if primary is not None else None

            servo_state = self.gimbal.update_from_target(primary, now)

            annotated = draw_detections(
                frame,
                detections,
                primary_id=primary_id,
                projections=proj_by_id,
            )

            ok_enc, enc_buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok_enc:
                self.annotated_slot.put(enc_buf.tobytes(), now)

            proc_ms = (time.perf_counter() - t_proc_start) * 1000.0
            proc_count += 1
            now_m = time.monotonic()
            if now_m - fps_t0 >= 1.0:
                proc_fps = proc_count / (now_m - fps_t0)
                proc_count = 0
                fps_t0 = now_m

            payload = {
                "t": now,
                "fps": round(proc_fps, 1),
                "capture_fps": round(self.receiver.capture_fps, 1),
                "latency_ms": round(proc_ms, 1),
                "frame_w": frame_w,
                "frame_h": frame_h,
                "focal_px": round(focal_px, 2),
                "source": self.source,
                "pi_host": self.pi_host,
                "pi_connected": self.receiver.connected,
                "primary_id": primary_id,
                "balls": balls,
                "servo": servo_state,
            }
            with self._state_lock:
                self.latest_payload = payload
            self.ws_hub.broadcast_threadsafe(json.dumps(payload))


# ── FastAPI App Factory & Endpoints ─────────────────────────────────────────


class ServoCommandRequest(BaseModel):
    type: str = "move"
    pan_deg: float | None = None
    tilt_deg: float | None = None
    d_pan_deg: float = 0.0
    d_tilt_deg: float = 0.0


class ServoConfigRequest(BaseModel):
    auto_track: bool | None = None
    invert_pan: bool | None = None
    invert_tilt: bool | None = None
    deadband_deg: float | None = None
    kp: float | None = None
    kd: float | None = None


class CalibrationRequest(BaseModel):
    focal_px: float | None = None
    calibrate_distance_m: float | None = None
    reset: bool = False


def create_app(runtime: TaurusRuntime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        runtime.start(loop)
        try:
            yield
        finally:
            runtime.stop()

    app = FastAPI(title="Taurus 3D Ball Tracking & Gimbal Server", lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if not VIEWER_HTML_PATH.exists():
            raise HTTPException(status_code=500, detail="backend/fpv_viewer.html not found")
        return HTMLResponse(VIEWER_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/video_feed")
    async def video_feed() -> StreamingResponse:
        async def frame_generator():
            last_seq = 0
            while True:
                jpeg, seq, _ = await asyncio.to_thread(runtime.annotated_slot.wait_next, last_seq, 0.5)
                if jpeg is None or seq == last_seq:
                    continue
                last_seq = seq
                header = (
                    b"--FRAME\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpeg + b"\r\n"

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=FRAME",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await runtime.ws_hub.register(ws)
        try:
            await ws.send_text(json.dumps(runtime.get_latest_payload()))
            while True:
                # Keep socket alive; ignore client pings or handle quick JSON actions
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_text(json.dumps(runtime.get_latest_payload()))
        except WebSocketDisconnect:
            pass
        finally:
            runtime.ws_hub.unregister(ws)

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        return runtime.get_latest_payload()

    @app.post("/api/servo/command")
    async def api_servo_command(req: ServoCommandRequest) -> dict[str, Any]:
        state = await asyncio.to_thread(
            runtime.gimbal.manual_command,
            req.type,
            req.pan_deg,
            req.tilt_deg,
            req.d_pan_deg,
            req.d_tilt_deg,
        )
        return {"ok": True, "servo": state}

    @app.post("/api/servo/config")
    async def api_servo_config(req: ServoConfigRequest) -> dict[str, Any]:
        state = runtime.gimbal.update_config(req.model_dump())
        return {"ok": True, "servo": state}

    @app.post("/api/calibration")
    async def api_calibration(req: CalibrationRequest) -> dict[str, Any]:
        try:
            if req.reset:
                return runtime.set_focal_px(None)
            if req.calibrate_distance_m is not None:
                return runtime.calibrate_at_distance(req.calibrate_distance_m)
            if req.focal_px is not None:
                return runtime.set_focal_px(req.focal_px)
            return runtime.set_focal_px(None)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return app


def parse_args() -> argparse.Namespace:
    defaults = provisional_config()
    parser = argparse.ArgumentParser(description="Taurus PC Vision + 3D FPV + Servo Trigger Server")
    parser.add_argument("--source", choices=["pi", "webcam", "mock"], default=os.getenv("TAURUS_SOURCE", "pi"))
    parser.add_argument("--pi-host", default=os.getenv("TAURUS_PI_HOST", defaults.pi_host))
    parser.add_argument("--pi-stream-port", type=int, default=int(os.getenv("TAURUS_PI_STREAM_PORT", str(defaults.pi_stream_port))))
    parser.add_argument("--pi-servo-port", type=int, default=int(os.getenv("TAURUS_PI_SERVO_PORT", str(defaults.pi_servo_port))))
    parser.add_argument("--focal-px", type=float, default=None, help="Override focal length in pixels")
    parser.add_argument("--no-auto-track", action="store_true", help="Start with servo auto-tracking disabled")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = provisional_config()
    if args.focal_px is not None:
        cfg.focal_px_override = args.focal_px

    runtime = TaurusRuntime(
        config=cfg,
        source=args.source,
        pi_host=args.pi_host,
        pi_stream_port=args.pi_stream_port,
        pi_servo_port=args.pi_servo_port,
        auto_track=not args.no_auto_track,
    )
    app = create_app(runtime)
    print(
        f"[Taurus Host] Dashboard: http://localhost:{args.port} | "
        f"Source: {args.source} ({args.pi_host}:{args.pi_stream_port}) | "
        f"Servo UDP -> {args.pi_host}:{args.pi_servo_port}",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
