"""Live Real-Time 3D Digital Twin Server (Pi Camera -> 3D Estimation -> Kalman -> Black-Void Three.js).

Reads live hardware MJPEG frames + per-frame timestamp & pan/tilt angle headers from
pihost.local:7123/stream.mjpg, detects the real yellow ball via YellowBallDetector,
estimates real-scale 3D position via PinholeBallDepthEstimator, transforms into world
coordinates via camera->tilt->pan->base->world (PoseProvider), filters position &
velocity with a 3D world-space Kalman filter, optionally auto-tracks via powerbank-safe
single-servo UDP triggers to pihost.local:7124, and pushes NUMBERS-ONLY telemetry over
WebSocket /ws to the standalone Three.js Digital Twin block.

Usage:
  .venv\\Scripts\\python.exe digital_twin\\live_twin_server.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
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
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

TWIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TWIN_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from digital_twin.pipeline import (
    CustomPiStreamReader,
    IdentityPoseProvider,
    PinholeBallDepthEstimator,
    WorldKalmanFilter3D,
    camera_to_world,
)
from taurus.config import YellowDetectorConfig
from taurus.tracking.boundary_tracker import AsyncPiServoSender
from taurus.vision.visualization import draw_detections
from taurus.vision.yellow_detector import YellowBallDetector

CONFIG_PATH = TWIN_DIR / "config.json"
FRONTEND_DIR = TWIN_DIR / "frontend"


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


class WebSocketHub:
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


class LiveDigitalTwinRuntime:
    """End-to-end live tracking runtime driving the black-void 3D Digital Twin."""

    def __init__(self, cfg: dict[str, Any], pi_host: str | None = None) -> None:
        self.cfg = cfg
        cam_cfg = cfg["camera"]
        obj_cfg = cfg["object"]
        det_cfg_raw = obj_cfg["detector"]
        kin_cfg = cfg["rig_kinematics"]
        kf_cfg = cfg["kalman"]

        self.pi_host = pi_host or cam_cfg["pi_host"]
        self.pi_stream_port = int(cam_cfg["stream_port"])
        self.pi_servo_port = int(cam_cfg["servo_port"])

        self.det_cfg = YellowDetectorConfig(
            hsv_lower=tuple(det_cfg_raw["hsv_lower"]),
            hsv_upper=tuple(det_cfg_raw["hsv_upper"]),
            min_circularity=float(det_cfg_raw["min_circularity"]),
            min_solidity=float(det_cfg_raw["min_solidity"]),
            min_extent=float(det_cfg_raw["min_extent"]),
            max_extent=float(det_cfg_raw["max_extent"]),
            min_fill_ratio=float(det_cfg_raw["min_fill_ratio"]),
            min_aspect_ratio=float(det_cfg_raw["min_aspect_ratio"]),
        )
        self.detector = YellowBallDetector(self.det_cfg)

        intr = cam_cfg["intrinsics"]
        self.depth_estimator = PinholeBallDepthEstimator(
            diameter_m=float(obj_cfg["diameter_m"]),
            fx=float(intr["fx"]),
            fy=float(intr["fy"]),
            cx=float(intr["cx"]),
            cy=float(intr["cy"]),
        )
        self.pose_provider = IdentityPoseProvider()
        self.kalman = WorldKalmanFilter3D(
            process_noise_pos=float(kf_cfg["process_noise_pos"]),
            process_noise_vel=float(kf_cfg["process_noise_vel"]),
            meas_noise_xy_m=float(kf_cfg["meas_noise_xy_m"]),
            meas_noise_depth_m=float(kf_cfg["meas_noise_depth_m"]),
            outlier_gate=float(kf_cfg["outlier_mahalanobis_gate"]),
            predict_max_lost_s=float(kf_cfg["predict_max_lost_s"]),
        )

        self.stream_reader = CustomPiStreamReader(self.pi_host, self.pi_stream_port)
        self.servo_sender = AsyncPiServoSender(self.pi_host, self.pi_servo_port, enabled=True)
        self.ws_hub = WebSocketHub()

        # Powerbank-safe auto-tracking state (default OFF so user can verify static world tracking first)
        self.auto_track = False
        self.invert_pan = False
        self.invert_tilt = False
        self.deadband_deg = float(kin_cfg["safety"]["deadband_deg"])
        self.max_step_deg = float(kin_cfg["safety"]["max_step_deg"])
        self.pan_limits = tuple(kin_cfg["pan_servo"]["safe_start_limits_deg"])
        self.tilt_limits = tuple(kin_cfg["tilt_servo"]["safe_start_limits_deg"])
        self._last_servo_send_s = 0.0
        self._servo_alt_axis = 0  # alternates pan/tilt when moving one servo at a time

        # Optional small camera preview (only encoded when at least 1 preview client is connected!)
        self._preview_clients = 0
        self._preview_cond = threading.Condition()
        self._preview_jpeg: bytes | None = None
        self._preview_seq = 0

        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._last_measured_r_px: float | None = None
        self.seq = 0
        self.latest_state: dict[str, Any] = self._build_idle_state()

    def _build_idle_state(self) -> dict[str, Any]:
        cam_cfg = self.cfg["camera"]
        obj_cfg = self.cfg["object"]
        kin_cfg = self.cfg["rig_kinematics"]
        return {
            "seq": 0,
            "t_capture_ms": time.time() * 1000.0,
            "t_send_ms": time.time() * 1000.0,
            "pipeline_ms": 0.0,
            "update_hz": 0.0,
            "capture_fps": 0.0,
            "source": "LIVE_PI",
            "pi_connected": False,
            "pi_host": self.pi_host,
            "auto_track": self.auto_track,
            "invert_pan": self.invert_pan,
            "invert_tilt": self.invert_tilt,
            "fx": round(self.depth_estimator.fx, 2),
            "object": {
                "id": obj_cfg["name"],
                "status": "LOST",
                "lost_for_s": 0.0,
                "confidence": 0.0,
                "diameter_m": float(obj_cfg["diameter_m"]),
                "color_hex": obj_cfg["color_hex"],
                "pos": [0.0, 0.35, -1.2],
                "vel": [0.0, 0.0, 0.0],
                "speed": 0.0,
                "distance_m": 0.0,
                "r_px": 0.0,
            },
            "rig": {
                "base_pos": [0.0, 0.0, 0.0],
                "base_quat": [0.0, 0.0, 0.0, 1.0],
                "pan_deg": 0.0,
                "tilt_deg": 0.0,
                "fov_v_deg": float(cam_cfg["fov_vertical_deg"]),
                "aspect": round(cam_cfg["width"] / cam_cfg["height"], 4),
                "offsets": {
                    "base_to_pan_m": kin_cfg["base_to_pan_m"],
                    "pan_to_tilt_m": kin_cfg["pan_to_tilt_m"],
                    "tilt_to_camera_m": kin_cfg["tilt_to_camera_m"],
                },
            },
        }

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self.ws_hub.bind_loop(loop)
        self.servo_sender.send_async({"type": "ping", "t": time.time()})
        self.stream_reader.start()
        self._worker = threading.Thread(target=self._run_loop, daemon=True, name="live-twin-worker")
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        self.stream_reader.stop()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
        self.servo_sender.close()

    def get_latest_state(self) -> dict[str, Any]:
        with self._state_lock:
            return dict(self.latest_state)

    def calibrate_at_1m(self, distance_m: float = 1.0) -> dict[str, Any]:
        r_px = self._last_measured_r_px
        if r_px is None or r_px <= 2.0:
            raise ValueError("Hold your yellow ball in front of the Pi camera first so it is detected.")
        d_px = 2.0 * r_px
        new_f = (d_px * float(distance_m)) / self.depth_estimator.diameter_m
        self.depth_estimator.fx = round(new_f, 2)
        self.depth_estimator.fy = round(new_f, 2)
        self.cfg["camera"]["intrinsics"]["fx"] = self.depth_estimator.fx
        self.cfg["camera"]["intrinsics"]["fy"] = self.depth_estimator.fy
        return {
            "ok": True,
            "fx": self.depth_estimator.fx,
            "measured_diameter_px": round(d_px, 1),
            "distance_m": distance_m,
        }

    def update_hsv(self, h_min: int, h_max: int, s_min: int, v_min: int) -> dict[str, Any]:
        self.det_cfg.hsv_lower = (int(h_min), int(s_min), int(v_min))
        self.det_cfg.hsv_upper = (int(h_max), 255, 255)
        return {"ok": True, "hsv_lower": list(self.det_cfg.hsv_lower), "hsv_upper": list(self.det_cfg.hsv_upper)}

    def _maybe_auto_track(self, det: Any, frame_w: int, frame_h: int, now_s: float) -> None:
        if not self.auto_track or det is None:
            return
        if (now_s - self._last_servo_send_s) < 0.08:  # <= 12.5 Hz smooth powerbank-safe cadence
            return

        dx_px = float(det.center_x) - (frame_w * 0.5)
        dy_px = float(det.center_y) - (frame_h * 0.5)
        yaw_err = math.degrees(math.atan2(dx_px, self.depth_estimator.fx))
        pitch_err = math.degrees(math.atan2(-dy_px, self.depth_estimator.fy))

        need_pan = abs(yaw_err) >= self.deadband_deg
        need_tilt = abs(pitch_err) >= self.deadband_deg
        if not need_pan and not need_tilt:
            return

        # Move one servo at a time to prevent SG90 powerbank voltage drops
        d_pan = 0.0
        d_tilt = 0.0
        move_pan = need_pan and (not need_tilt or (self._servo_alt_axis % 2 == 0))
        if move_pan:
            step = max(-self.max_step_deg, min(self.max_step_deg, yaw_err * 0.40))
            d_pan = -step if self.invert_pan else step
        else:
            step = max(-self.max_step_deg, min(self.max_step_deg, pitch_err * 0.40))
            d_tilt = -step if self.invert_tilt else step
        self._servo_alt_axis += 1
        self._last_servo_send_s = now_s

        self.servo_sender.send_async(
            {
                "type": "delta",
                "d_pan_deg": round(d_pan, 2),
                "d_tilt_deg": round(d_tilt, 2),
                "t": time.time(),
            }
        )

    def _run_loop(self) -> None:
        last_seq = 0
        proc_fps = 0.0
        proc_count = 0
        fps_t0 = time.monotonic()

        kin_cfg = self.cfg["rig_kinematics"]
        offsets = {
            "base_to_pan_m": kin_cfg["base_to_pan_m"],
            "pan_to_tilt_m": kin_cfg["pan_to_tilt_m"],
            "tilt_to_camera_m": kin_cfg["tilt_to_camera_m"],
        }
        cam_cfg = self.cfg["camera"]
        obj_cfg = self.cfg["object"]

        while not self._stop.is_set():
            pkt = self.stream_reader.wait_next(last_seq, timeout=0.25)
            now_mono = time.monotonic()

            if pkt is None:
                # Keep broadcasting heartbeat when Pi is offline or paused
                idle = self.get_latest_state()
                idle["pi_connected"] = self.stream_reader.connected
                idle["capture_fps"] = round(self.stream_reader.capture_fps, 1)
                idle["t_send_ms"] = time.time() * 1000.0
                if not self.stream_reader.connected:
                    idle["object"]["status"] = "LOST"
                with self._state_lock:
                    self.latest_state = idle
                self.ws_hub.broadcast_threadsafe(json.dumps(idle))
                continue

            last_seq = pkt.seq
            t_proc_start = time.perf_counter()

            arr = np.frombuffer(pkt.jpeg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            frame_h, frame_w = frame.shape[:2]
            self.depth_estimator.cx = frame_w * 0.5
            self.depth_estimator.cy = frame_h * 0.5

            detections = self.detector.detect(frame, timestamp_seconds=pkt.rx_mono_s)
            primary = detections[0] if detections else None

            base_pos, base_rot = self.pose_provider.get_base_pose(pkt.rx_mono_s)

            meas_world: np.ndarray | None = None
            _, r_cam_to_world, cam_origin_world = camera_to_world(
                np.zeros(3, dtype=np.float64),
                pkt.pan_deg,
                pkt.tilt_deg,
                offsets,
                base_pos,
                base_rot,
            )

            r_px = 0.0
            if primary is not None:
                r_px = float(primary.radius)
                self._last_measured_r_px = r_px
                est = self.depth_estimator.estimate_camera_xyz(primary, frame_w, frame_h)
                if est is not None:
                    xyz_cam, _ = est
                    meas_world, r_cam_to_world, cam_origin_world = camera_to_world(
                        xyz_cam,
                        pkt.pan_deg,
                        pkt.tilt_deg,
                        offsets,
                        base_pos,
                        base_rot,
                    )

            status, pos_w, vel_w, confidence, lost_for_s = self.kalman.update(
                meas_world, r_cam_to_world, pkt.rx_mono_s
            )

            self._maybe_auto_track(primary, frame_w, frame_h, pkt.rx_mono_s)

            speed = float(np.linalg.norm(vel_w))
            dist_m = float(np.linalg.norm(pos_w - cam_origin_world)) if status != "LOST" else 0.0

            # Only encode optional tiny preview thumbnail if browser toggled preview ON!
            if self._preview_clients > 0:
                small = cv2.resize(frame, (320, 180))
                scale_x = 320.0 / frame_w
                scale_y = 180.0 / frame_h
                scaled_dets = []
                for d in detections[:3]:
                    scaled_dets.append(
                        type(
                            "SmallDet",
                            (),
                            {
                                "id": d.id,
                                "center_x": d.center_x * scale_x,
                                "center_y": d.center_y * scale_y,
                                "radius": max(2.0, d.radius * scale_x),
                            },
                        )()
                    )
                annotated = draw_detections(small, scaled_dets, primary_id=(primary.id if primary else None))
                ok_enc, enc_buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok_enc:
                    with self._preview_cond:
                        self._preview_jpeg = enc_buf.tobytes()
                        self._preview_seq += 1
                        self._preview_cond.notify_all()

            proc_ms = (time.perf_counter() - t_proc_start) * 1000.0
            proc_count += 1
            if now_mono - fps_t0 >= 1.0:
                proc_fps = proc_count / (now_mono - fps_t0)
                proc_count = 0
                fps_t0 = now_mono

            self.seq += 1
            t_send_ms = time.time() * 1000.0
            payload = {
                "seq": self.seq,
                "t_capture_ms": pkt.sensor_ts_ms,
                "t_send_ms": t_send_ms,
                "pipeline_ms": round(proc_ms, 1),
                "update_hz": round(proc_fps, 1),
                "capture_fps": round(self.stream_reader.capture_fps, 1),
                "source": "LIVE_PI",
                "pi_connected": self.stream_reader.connected,
                "pi_host": self.pi_host,
                "auto_track": self.auto_track,
                "invert_pan": self.invert_pan,
                "invert_tilt": self.invert_tilt,
                "fx": round(self.depth_estimator.fx, 2),
                "object": {
                    "id": obj_cfg["name"],
                    "status": status,
                    "lost_for_s": round(lost_for_s, 3),
                    "confidence": round(confidence, 3),
                    "diameter_m": float(obj_cfg["diameter_m"]),
                    "color_hex": obj_cfg["color_hex"],
                    "pos": [round(float(v), 4) for v in pos_w],
                    "vel": [round(float(v), 4) for v in vel_w],
                    "speed": round(speed, 3),
                    "distance_m": round(dist_m, 3),
                    "r_px": round(r_px, 1),
                },
                "rig": {
                    "base_pos": [round(float(v), 4) for v in base_pos],
                    "base_quat": [0.0, 0.0, 0.0, 1.0],
                    "pan_deg": round(pkt.pan_deg, 2),
                    "tilt_deg": round(pkt.tilt_deg, 2),
                    "fov_v_deg": float(cam_cfg["fov_vertical_deg"]),
                    "aspect": round(frame_w / max(1, frame_h), 4),
                    "offsets": offsets,
                },
            }
            with self._state_lock:
                self.latest_state = payload
            self.ws_hub.broadcast_threadsafe(json.dumps(payload))


class ControlRequest(BaseModel):
    auto_track: bool | None = None
    invert_pan: bool | None = None
    invert_tilt: bool | None = None
    center_servos: bool = False
    reset_kalman: bool = False
    calibrate_1m: bool = False
    h_min: int | None = None
    h_max: int | None = None
    s_min: int | None = None
    v_min: int | None = None


def create_app(pi_host: str | None = None) -> FastAPI:
    cfg = load_config()
    runtime = LiveDigitalTwinRuntime(cfg, pi_host=pi_host)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        runtime.start(loop)
        try:
            yield
        finally:
            runtime.stop()

    app = FastAPI(title="Taurus Real-Time 3D Digital Twin (Live Pi)", lifespan=lifespan)
    app.state.runtime = runtime
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    @app.get("/api/config")
    async def api_config() -> dict[str, Any]:
        return cfg

    @app.get("/api/state")
    async def api_state() -> dict[str, Any]:
        return runtime.get_latest_state()

    @app.post("/api/control")
    async def api_control(req: ControlRequest) -> dict[str, Any]:
        resp: dict[str, Any] = {"ok": True}
        if req.auto_track is not None:
            runtime.auto_track = bool(req.auto_track)
        if req.invert_pan is not None:
            runtime.invert_pan = bool(req.invert_pan)
        if req.invert_tilt is not None:
            runtime.invert_tilt = bool(req.invert_tilt)
        if req.center_servos:
            runtime.servo_sender.send_async({"type": "center", "t": time.time()})
        if req.reset_kalman:
            runtime.kalman.reset()
        if req.calibrate_1m:
            try:
                resp["calibration"] = runtime.calibrate_at_1m(1.0)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        if all(v is not None for v in (req.h_min, req.h_max, req.s_min, req.v_min)):
            resp["hsv"] = runtime.update_hsv(req.h_min, req.h_max, req.s_min, req.v_min)
        resp["state"] = runtime.get_latest_state()
        return resp

    @app.get("/preview_feed")
    async def preview_feed() -> StreamingResponse:
        async def gen():
            runtime._preview_clients += 1
            last_seq = 0
            try:
                while True:
                    def wait_fn():
                        with runtime._preview_cond:
                            if runtime._preview_seq == last_seq:
                                runtime._preview_cond.wait(timeout=0.5)
                            return runtime._preview_jpeg, runtime._preview_seq

                    jpeg, seq = await asyncio.to_thread(wait_fn)
                    if jpeg is None or seq == last_seq:
                        continue
                    last_seq = seq
                    yield (
                        b"--FRAME\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        + jpeg
                        + b"\r\n"
                    )
            finally:
                runtime._preview_clients = max(0, runtime._preview_clients - 1)

        return StreamingResponse(
            gen(),
            media_type="multipart/x-mixed-replace; boundary=FRAME",
            headers={"Cache-Control": "no-cache, no-store"},
        )

    @app.websocket("/ws")
    async def ws_telemetry(ws: WebSocket) -> None:
        await runtime.ws_hub.register(ws)
        try:
            await ws.send_text(json.dumps(runtime.get_latest_state()))
            while True:
                raw = await ws.receive_text()
                data = json.loads(raw)
                if data.get("type") == "ping":
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "pong",
                                "client_t_ms": data.get("client_t_ms"),
                                "server_t_ms": time.time() * 1000.0,
                            }
                        )
                    )
        except WebSocketDisconnect:
            pass
        finally:
            runtime.ws_hub.unregister(ws)

    return app


def main() -> None:
    cfg = load_config()
    srv = cfg["server"]
    parser = argparse.ArgumentParser(description="Taurus Live 3D Digital Twin Server")
    parser.add_argument("--pi-host", default=os.getenv("TAURUS_PI_HOST", cfg["camera"]["pi_host"]))
    parser.add_argument("--host", default=srv["host"])
    parser.add_argument("--port", type=int, default=int(srv["port"]))
    args = parser.parse_args()

    app = create_app(pi_host=args.pi_host)
    print(f"[Taurus Live 3D Digital Twin] http://{args.host}:{args.port} <- {args.pi_host}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
