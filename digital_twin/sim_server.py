"""Step 1: Simulated 3D Digital Twin WebSocket Server (no hardware required).

Streams numbers-only 3D object + pan-tilt rig telemetry at 30 Hz over WS /ws
using the exact schema that Steps 3-6 (live Pi camera + Kalman filter) will emit.

Usage:
  .venv\\Scripts\\python.exe digital_twin\\sim_server.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

TWIN_DIR = Path(__file__).resolve().parent
CONFIG_PATH = TWIN_DIR / "config.json"
FRONTEND_DIR = TWIN_DIR / "frontend"


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


class SimulatedObjectWorld:
    """Generates realistic non-planar 3D object motion, pan-tilt rig angles, and dropout events."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.mode = "free_3d"  # "free_3d" | "toss_arcs" | "static_pan"
        self.speed_scale = 1.0
        self.t0 = time.perf_counter()
        self.seq = 0

        # Simulated loss state (for testing 0.5 s Kalman prediction + fade -> LOST)
        self._loss_start_t: float | None = None
        self._loss_duration_s = 0.95
        self._frozen_pos = [0.0, 0.3, -1.4]
        self._frozen_vel = [0.0, 0.0, 0.0]

        # Smoothed rig angles (simulates servo slew model)
        self.pan_deg = 0.0
        self.tilt_deg = 0.0
        self._last_step_t = time.perf_counter()

    def set_mode(self, mode: str) -> None:
        if mode in ("free_3d", "toss_arcs", "static_pan"):
            self.mode = mode

    def trigger_loss(self, duration_s: float = 0.95) -> None:
        self._loss_start_t = time.perf_counter()
        self._loss_duration_s = max(0.6, min(3.0, duration_s))

    def _eval_trajectory(self, t: float) -> tuple[list[float], list[float]]:
        """Return world position [x, y, z] (meters) and exact analytic velocity [vx, vy, vz] (m/s).

        Coordinate convention (Three.js world):
          +X right, +Y up (floor at y=0), -Z forward from rig base at (0, 0, 0).
        """
        s = self.speed_scale
        if self.mode == "static_pan":
            return [0.18, 0.42, -1.45], [0.0, 0.0, 0.0]

        if self.mode == "toss_arcs":
            # Repeating 3D parabolic toss arcs with varying lateral & depth trajectories
            period = 1.75 / max(0.25, s)
            cycle = int(t // period)
            u = t % period
            g = 6.2 * (s * s)  # lively tabletop-scale arc gravity

            # Alternate launch sides in X and Z so motion is genuinely 3D
            direction = 1.0 if (cycle % 2 == 0) else -1.0
            x0 = -0.85 * direction
            vx = (1.70 / period) * direction
            z0 = -1.15 - 0.35 * math.sin(cycle * 1.3)
            vz = (0.70 * math.cos(cycle * 1.1)) / period
            vy0 = 0.5 * g * period
            y0 = 0.08

            x = x0 + vx * u
            y = y0 + vy0 * u - 0.5 * g * u * u
            z = z0 + vz * u
            vy = vy0 - g * u
            return [x, max(0.04, y), z], [vx, vy, vz]

        # Default: "free_3d" — smooth non-planar 3D figure-8 + vertical wave + depth sweep
        wt = t * s
        ax, wx = 0.88, 1.05
        ay, wy = 0.38, 1.55
        az, wz = 0.62, 0.72

        x = ax * math.sin(wx * wt)
        y = 0.58 + ay * math.sin(wy * wt + 0.6)
        z = -1.65 + az * math.cos(wz * wt)

        vx = ax * wx * s * math.cos(wx * wt)
        vy = ay * wy * s * math.cos(wy * wt + 0.6)
        vz = -az * wz * s * math.sin(wz * wt)
        return [x, y, z], [vx, vy, vz]

    def step(self) -> dict[str, Any]:
        t_perf = time.perf_counter()
        t_capture_ms = time.time() * 1000.0
        dt = max(1e-3, min(0.1, t_perf - self._last_step_t))
        self._last_step_t = t_perf
        elapsed = t_perf - self.t0
        self.seq += 1

        true_pos, true_vel = self._eval_trajectory(elapsed)

        # Simulate tracking / predicting (<= 0.5s) / lost (> 0.5s)
        predict_max = float(self.cfg["kalman"]["predict_max_lost_s"])
        status = "TRACKING"
        lost_for_s = 0.0
        confidence = 1.0
        out_pos = true_pos
        out_vel = true_vel

        if self._loss_start_t is not None:
            lost_for_s = t_perf - self._loss_start_t
            if lost_for_s >= self._loss_duration_s:
                self._loss_start_t = None
                lost_for_s = 0.0
            else:
                if lost_for_s <= 0.05:
                    self._frozen_pos = list(true_pos)
                    self._frozen_vel = list(true_vel)
                if lost_for_s <= predict_max:
                    status = "PREDICTING"
                    confidence = max(0.15, 1.0 - (lost_for_s / predict_max))
                    # Constant-velocity prediction during dropout
                    out_pos = [
                        self._frozen_pos[i] + self._frozen_vel[i] * lost_for_s for i in range(3)
                    ]
                    out_vel = list(self._frozen_vel)
                else:
                    status = "LOST"
                    confidence = 0.0
                    out_pos = [
                        self._frozen_pos[i] + self._frozen_vel[i] * predict_max for i in range(3)
                    ]
                    out_vel = [0.0, 0.0, 0.0]

        # Rig target pan/tilt angles (using servo speed model)
        kin = self.cfg["rig_kinematics"]
        cam_origin = [
            kin["base_to_pan_m"][i] + kin["pan_to_tilt_m"][i] + kin["tilt_to_camera_m"][i]
            for i in range(3)
        ]

        if self.mode == "static_pan":
            target_pan = 40.0 * math.sin(elapsed * 0.9 * self.speed_scale)
            target_tilt = 14.0 * math.cos(elapsed * 0.65 * self.speed_scale)
        else:
            dx = out_pos[0] - cam_origin[0]
            dy = out_pos[1] - cam_origin[1]
            dz = -(out_pos[2] - cam_origin[2])  # forward along -Z
            horiz = max(0.05, math.hypot(dx, dz))
            target_pan = math.degrees(math.atan2(dx, max(0.05, dz)))
            target_tilt = math.degrees(math.atan2(dy, horiz))

        # Clamp within safe start limits (-45..45) and slew with servo speed model
        pan_min, pan_max = kin["pan_servo"]["safe_start_limits_deg"]
        tilt_min, tilt_max = kin["tilt_servo"]["safe_start_limits_deg"]
        target_pan = max(pan_min, min(pan_max, target_pan))
        target_tilt = max(tilt_min, min(tilt_max, target_tilt))

        max_pan_step = float(kin["pan_servo"]["estimated_speed_deg_per_s"]) * dt
        max_tilt_step = float(kin["tilt_servo"]["estimated_speed_deg_per_s"]) * dt
        self.pan_deg += max(-max_pan_step, min(max_pan_step, target_pan - self.pan_deg))
        self.tilt_deg += max(-max_tilt_step, min(max_tilt_step, target_tilt - self.tilt_deg))

        dist_m = math.sqrt(
            (out_pos[0] - cam_origin[0]) ** 2
            + (out_pos[1] - cam_origin[1]) ** 2
            + (out_pos[2] - cam_origin[2]) ** 2
        )
        speed = math.sqrt(out_vel[0] ** 2 + out_vel[1] ** 2 + out_vel[2] ** 2)

        t_send_ms = time.time() * 1000.0
        # Simulated small sensor+CV processing latency (~8-14 ms)
        pipeline_ms = round((t_send_ms - t_capture_ms) + 8.5, 1)

        cam_cfg = self.cfg["camera"]
        obj_cfg = self.cfg["object"]
        return {
            "seq": self.seq,
            "t_capture_ms": t_capture_ms,
            "t_send_ms": t_send_ms,
            "pipeline_ms": pipeline_ms,
            "update_hz": float(self.cfg["server"]["sim_update_hz"]),
            "source": "SIMULATED",
            "mode": self.mode,
            "speed_scale": self.speed_scale,
            "object": {
                "id": obj_cfg["name"],
                "status": status,
                "lost_for_s": round(lost_for_s, 3),
                "confidence": round(confidence, 3),
                "diameter_m": float(obj_cfg["diameter_m"]),
                "color_hex": obj_cfg["color_hex"],
                "pos": [round(v, 4) for v in out_pos],
                "vel": [round(v, 4) for v in out_vel],
                "speed": round(speed, 3),
                "distance_m": round(dist_m, 3),
            },
            "rig": {
                "base_pos": [0.0, 0.0, 0.0],
                "base_quat": [0.0, 0.0, 0.0, 1.0],
                "pan_deg": round(self.pan_deg, 2),
                "tilt_deg": round(self.tilt_deg, 2),
                "fov_v_deg": float(cam_cfg["fov_vertical_deg"]),
                "aspect": round(cam_cfg["width"] / cam_cfg["height"], 4),
                "offsets": {
                    "base_to_pan_m": kin["base_to_pan_m"],
                    "pan_to_tilt_m": kin["pan_to_tilt_m"],
                    "tilt_to_camera_m": kin["tilt_to_camera_m"],
                },
            },
        }


class SimControlRequest(BaseModel):
    mode: str | None = None
    speed_scale: float | None = None
    trigger_loss: bool = False


def create_app() -> FastAPI:
    cfg = load_config()
    world = SimulatedObjectWorld(cfg)
    app = FastAPI(title="Taurus 3D Digital Twin (Step 1 — Simulated)")
    app.state.cfg = cfg
    app.state.world = world

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return cfg

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return world.step()

    @app.post("/api/sim")
    async def control_sim(req: SimControlRequest) -> dict[str, Any]:
        if req.mode is not None:
            world.set_mode(req.mode)
        if req.speed_scale is not None:
            world.speed_scale = max(0.2, min(2.5, float(req.speed_scale)))
        if req.trigger_loss:
            world.trigger_loss()
        return {"ok": True, "mode": world.mode, "speed_scale": world.speed_scale}

    @app.websocket("/ws")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        hz = max(1, int(cfg["server"]["sim_update_hz"]))
        interval = 1.0 / hz

        async def recv_loop() -> None:
            try:
                while True:
                    msg = await ws.receive_text()
                    data = json.loads(msg)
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
                    elif data.get("type") == "sim":
                        if "mode" in data:
                            world.set_mode(data["mode"])
                        if "speed_scale" in data:
                            world.speed_scale = max(0.2, min(2.5, float(data["speed_scale"])))
                        if data.get("trigger_loss"):
                            world.trigger_loss()
            except Exception:
                pass

        recv_task = asyncio.create_task(recv_loop())
        try:
            while True:
                t_loop = time.perf_counter()
                payload = world.step()
                await ws.send_text(json.dumps(payload))
                sleep_s = interval - (time.perf_counter() - t_loop)
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
        except WebSocketDisconnect:
            pass
        finally:
            recv_task.cancel()

    return app


def main() -> None:
    cfg = load_config()
    srv = cfg["server"]
    parser = argparse.ArgumentParser(description="Taurus Step 1 — Simulated 3D Digital Twin Server")
    parser.add_argument("--host", default=srv["host"])
    parser.add_argument("--port", type=int, default=int(srv["port"]))
    args = parser.parse_args()

    app = create_app()
    print(f"[Taurus Digital Twin — Step 1 SIM] http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
