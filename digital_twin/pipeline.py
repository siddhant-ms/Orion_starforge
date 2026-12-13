"""Real-time 3D Digital Twin pipeline: custom Pi MJPEG header reader, swappable depth
estimator, kinematic transform chain (camera->tilt->pan->base->world), PoseProvider,
and 3D world-space Kalman filter with anisotropic depth noise & outlier rejection.
"""

from __future__ import annotations

import http.client
import math
import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


# ── Custom Per-Frame Header MJPEG Reader (newest-frame-only) ────────────────


@dataclass
class FramePacket:
    jpeg: bytes
    sensor_ts_ms: float
    rx_mono_s: float
    rx_wall_ms: float
    pan_deg: float
    tilt_deg: float
    seq: int


class CustomPiStreamReader(threading.Thread):
    """Custom multipart MJPEG reader that preserves X-Timestamp-Ms / X-Pan-Deg / X-Tilt-Deg.

    cv2.VideoCapture discards custom multipart headers and buffers old frames.
    This reader parses every --FRAME header directly off the TCP socket and keeps
    ONLY the latest complete frame.
    """

    def __init__(self, host: str, port: int = 7123, path: str = "/stream.mjpg") -> None:
        super().__init__(daemon=True, name="twin-pi-stream-reader")
        self.host = host
        self.port = port
        self.path = path

        self._cond = threading.Condition()
        self._latest: FramePacket | None = None
        self._seq = 0
        self.connected = False
        self.last_error: str | None = None
        self.capture_fps = 0.0
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def wait_next(self, last_seq: int, timeout: float = 0.25) -> FramePacket | None:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            if self._seq == last_seq:
                return None
            return self._latest

    def _read_exact(self, fp, n: int) -> bytes:
        chunks = []
        remaining = n
        while remaining > 0 and not self._stop.is_set():
            data = fp.read(remaining)
            if not data:
                raise ConnectionError("Pi stream EOF during frame body")
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks)

    def run(self) -> None:
        fps_count = 0
        fps_t0 = time.monotonic()

        while not self._stop.is_set():
            conn: http.client.HTTPConnection | None = None
            try:
                # Resolve once per reconnect to avoid repeated mDNS stalls on Windows
                resolved_ip = socket.gethostbyname(self.host)
                conn = http.client.HTTPConnection(resolved_ip, self.port, timeout=2.5)
                conn.connect()
                if conn.sock is not None:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 256 * 1024)
                    conn.sock.settimeout(3.0)
                conn.request("GET", self.path, headers={"Host": self.host, "Connection": "close"})
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"Pi stream HTTP {resp.status} {resp.reason}")

                self.connected = True
                self.last_error = None
                sock = conn.sock
                buf = bytearray()

                # Read large chunks directly and ALWAYS jump to the LAST complete JPEG frame
                # in the buffer (skipping any stale frames that piled up during Wi-Fi jitter!)
                while not self._stop.is_set():
                    chunk = sock.recv(65536) if sock is not None else resp.read(32768)
                    if not chunk:
                        raise ConnectionError("Pi stream closed")
                    buf.extend(chunk)

                    latest_jpeg: bytes | None = None
                    latest_headers: dict[str, str] = {}

                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi == -1:
                            if len(buf) > 512:
                                del buf[:-512]
                            break
                        eoi = buf.find(b"\xff\xd9", soi + 2)
                        if eoi == -1:
                            if len(buf) > 2_000_000:
                                buf.clear()
                            break

                        # Parse optional --FRAME headers just before SOI (for pan/tilt telemetry)
                        hdr_start = buf.rfind(b"--FRAME", 0, soi)
                        if hdr_start != -1:
                            hdr_raw = bytes(buf[hdr_start:soi]).decode("ascii", errors="ignore")
                            parsed: dict[str, str] = {}
                            for hline in hdr_raw.splitlines():
                                if ":" in hline:
                                    k, v = hline.split(":", 1)
                                    parsed[k.strip().lower()] = v.strip()
                            latest_headers = parsed

                        latest_jpeg = bytes(buf[soi : eoi + 2])
                        del buf[: eoi + 2]

                    if latest_jpeg is None:
                        continue

                    rx_wall_ms = time.time() * 1000.0
                    rx_mono_s = time.monotonic()
                    sensor_ts_ms = float(latest_headers.get("x-timestamp-ms", str(rx_wall_ms)))
                    pan_deg = float(latest_headers.get("x-pan-deg", "0.0"))
                    tilt_deg = float(latest_headers.get("x-tilt-deg", "0.0"))

                    with self._cond:
                        self._seq += 1
                        self._latest = FramePacket(
                            jpeg=latest_jpeg,
                            sensor_ts_ms=sensor_ts_ms,
                            rx_mono_s=rx_mono_s,
                            rx_wall_ms=rx_wall_ms,
                            pan_deg=pan_deg,
                            tilt_deg=tilt_deg,
                            seq=self._seq,
                        )
                        self._cond.notify_all()

                    fps_count += 1
                    if rx_mono_s - fps_t0 >= 1.0:
                        self.capture_fps = fps_count / (rx_mono_s - fps_t0)
                        fps_count = 0
                        fps_t0 = rx_mono_s
            except Exception as exc:
                self.connected = False
                self.last_error = str(exc)
                self.capture_fps = 0.0
                time.sleep(0.35)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass


# ── Swappable Depth Estimation Interface ────────────────────────────────────


class DepthEstimator(ABC):
    """Swappable 3D position estimator in camera coordinates (+X right, +Y up, -Z forward)."""

    @abstractmethod
    def estimate_camera_xyz(
        self,
        detection: Any,
        frame_w: int,
        frame_h: int,
    ) -> tuple[np.ndarray, float] | None:
        """Return (xyz_cam [3], distance_m) in camera frame (+X right, +Y up, -Z forward)."""


class PinholeBallDepthEstimator(DepthEstimator):
    """Monocular pinhole depth estimator for a spherical ball of known diameter."""

    def __init__(
        self,
        diameter_m: float,
        fx: float,
        fy: float,
        cx: float | None = None,
        cy: float | None = None,
        min_depth_m: float = 0.12,
        max_depth_m: float = 8.0,
    ) -> None:
        self.diameter_m = float(diameter_m)
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = cx
        self.cy = cy
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m

    def estimate_camera_xyz(
        self,
        detection: Any,
        frame_w: int,
        frame_h: int,
    ) -> tuple[np.ndarray, float] | None:
        d_px = 2.0 * float(detection.radius)
        if d_px <= 2.0:
            return None

        cx0 = float(self.cx) if self.cx is not None else (frame_w * 0.5)
        cy0 = float(self.cy) if self.cy is not None else (frame_h * 0.5)

        f_avg = 0.5 * (self.fx + self.fy)
        depth = (f_avg * self.diameter_m) / d_px
        depth = max(self.min_depth_m, min(self.max_depth_m, depth))

        x_cam = ((float(detection.center_x) - cx0) * depth) / self.fx
        y_cam = -((float(detection.center_y) - cy0) * depth) / self.fy  # +Y is up
        z_cam = -depth  # -Z is forward (Three.js right-handed camera frame)

        xyz = np.array([x_cam, y_cam, z_cam], dtype=np.float64)
        return xyz, float(np.linalg.norm(xyz))


# ── PoseProvider & Kinematic Transform Chain (camera->tilt->pan->base->world) ─


class PoseProvider(ABC):
    """Supplies the base-to-world 6-DoF pose (identity now; wheel encoders + IMU / VO later)."""

    @abstractmethod
    def get_base_pose(self, timestamp_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (base_pos_world [3], base_rot_matrix [3x3])."""


class IdentityPoseProvider(PoseProvider):
    """Default stationary base pose (swap with RC car odometry later)."""

    def __init__(self) -> None:
        self._pos = np.zeros(3, dtype=np.float64)
        self._rot = np.eye(3, dtype=np.float64)

    def get_base_pose(self, timestamp_s: float) -> tuple[np.ndarray, np.ndarray]:
        return self._pos, self._rot


def rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def camera_to_world(
    p_cam: np.ndarray,
    pan_deg: float,
    tilt_deg: float,
    offsets: dict[str, list[float]],
    base_pos: np.ndarray,
    base_rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform camera-frame 3D point into world frame via camera->tilt->pan->base->world.

    Matches twin_scene.js rig hierarchy exactly:
      - Pan rotation around +Y by -pan_deg (+pan turns camera right toward +X)
      - Tilt rotation around +X by +tilt_deg (+tilt pitches camera up toward +Y)
      - Camera offset along local [x, y, -z_forward]

    Returns:
      (p_world [3], R_cam_to_world [3x3], cam_origin_world [3])
    """
    t_b2p = np.array(offsets.get("base_to_pan_m", [0.0, 0.04, 0.0]), dtype=np.float64)
    t_p2t = np.array(offsets.get("pan_to_tilt_m", [0.0, 0.035, 0.0]), dtype=np.float64)
    t2c_raw = offsets.get("tilt_to_camera_m", [0.0, 0.02, 0.025])
    t_t2c = np.array([t2c_raw[0], t2c_raw[1], -t2c_raw[2]], dtype=np.float64)

    r_pan = rot_y(math.radians(-pan_deg))
    r_tilt = rot_x(math.radians(tilt_deg))

    # Point transform: camera -> tilt -> pan -> base -> world
    p_tilt = p_cam + t_t2c
    p_pan = (r_tilt @ p_tilt) + t_p2t
    p_base = (r_pan @ p_pan) + t_b2p
    p_world = (base_rot @ p_base) + base_pos

    # Camera origin in world coordinates (p_cam = 0)
    origin_base = (r_pan @ ((r_tilt @ t_t2c) + t_p2t)) + t_b2p
    origin_world = (base_rot @ origin_base) + base_pos

    r_cam_to_world = base_rot @ r_pan @ r_tilt
    return p_world, r_cam_to_world, origin_world


# ── 3D World-Space Constant-Velocity Kalman Filter ──────────────────────────


class WorldKalmanFilter3D:
    """6-state [x, y, z, vx, vy, vz] Kalman filter in WORLD coordinates.

    Features:
      - Uses real frame-to-frame dt
      - Higher measurement noise along the camera depth axis (rotated into world frame)
      - Mahalanobis outlier rejection gate
      - Predicts up to `predict_max_lost_s` (0.5 s) on lost detection, then marks LOST
    """

    def __init__(
        self,
        process_noise_pos: float = 0.05,
        process_noise_vel: float = 1.2,
        meas_noise_xy_m: float = 0.012,
        meas_noise_depth_m: float = 0.065,
        outlier_gate: float = 4.0,
        predict_max_lost_s: float = 0.5,
    ) -> None:
        self.q_pos = float(process_noise_pos)
        self.q_vel = float(process_noise_vel)
        self.r_xy = float(meas_noise_xy_m)
        self.r_depth = float(meas_noise_depth_m)
        self.outlier_gate_sq = float(outlier_gate) ** 2
        self.predict_max_lost_s = float(predict_max_lost_s)

        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 0.5
        self.H = np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)])

        self.initialized = False
        self.last_predict_ts: float = 0.0
        self.last_meas_ts: float = 0.0
        self.consecutive_outliers: int = 0

    def reset(self) -> None:
        self.initialized = False
        self.consecutive_outliers = 0

    def _predict_step(self, dt: float) -> None:
        dt = max(1e-3, min(0.25, dt))
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        # Constant-velocity process noise with gentle velocity damping during long coasts
        Q = np.diag([
            (self.q_pos * dt) ** 2,
            (self.q_pos * dt) ** 2,
            (self.q_pos * dt) ** 2,
            (self.q_vel * dt) ** 2,
            (self.q_vel * dt) ** 2,
            (self.q_vel * dt) ** 2,
        ])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(
        self,
        meas_world: np.ndarray | None,
        r_cam_to_world: np.ndarray,
        now_s: float,
    ) -> tuple[str, np.ndarray, np.ndarray, float, float]:
        """Step filter and return (status, pos_world, vel_world, confidence, lost_for_s)."""
        if not self.initialized:
            if meas_world is None:
                return "LOST", np.zeros(3), np.zeros(3), 0.0, 999.0
            self.x[:3] = meas_world
            self.x[3:] = 0.0
            self.P = np.diag([0.04, 0.04, 0.08, 0.8, 0.8, 0.8])
            self.initialized = True
            self.last_predict_ts = now_s
            self.last_meas_ts = now_s
            self.consecutive_outliers = 0
            return "TRACKING", self.x[:3].copy(), self.x[3:].copy(), 1.0, 0.0

        dt = max(1e-3, now_s - self.last_predict_ts)
        self._predict_step(dt)
        self.last_predict_ts = now_s

        if meas_world is not None:
            # Anisotropic measurement covariance: noisier along camera optical Z axis
            R_cam = np.diag([self.r_xy ** 2, self.r_xy ** 2, self.r_depth ** 2])
            R_world = r_cam_to_world @ R_cam @ r_cam_to_world.T

            y_innov = meas_world - (self.H @ self.x)
            S = self.H @ self.P @ self.H.T + R_world
            try:
                S_inv = np.linalg.inv(S)
                mahal_sq = float(y_innov.T @ S_inv @ y_innov)
            except np.linalg.LinAlgError:
                S_inv = np.eye(3)
                mahal_sq = 0.0

            # Reject single-frame jump outliers; if 3 consecutive outliers occur, re-lock cleanly
            if mahal_sq <= self.outlier_gate_sq or self.consecutive_outliers >= 2:
                if self.consecutive_outliers >= 2:
                    # Fast re-acquisition on genuine rapid movement / jump
                    self.x[:3] = meas_world
                    self.x[3:] = 0.0
                    self.P = np.diag([0.04, 0.04, 0.08, 0.8, 0.8, 0.8])
                else:
                    K = self.P @ self.H.T @ S_inv
                    self.x = self.x + K @ y_innov
                    I = np.eye(6, dtype=np.float64)
                    self.P = (I - K @ self.H) @ self.P
                self.last_meas_ts = now_s
                self.consecutive_outliers = 0
                return "TRACKING", self.x[:3].copy(), self.x[3:].copy(), 1.0, 0.0
            else:
                self.consecutive_outliers += 1

        lost_for_s = max(0.0, now_s - self.last_meas_ts)
        if lost_for_s <= self.predict_max_lost_s:
            conf = max(0.15, 1.0 - (lost_for_s / self.predict_max_lost_s))
            return "PREDICTING", self.x[:3].copy(), self.x[3:].copy(), conf, lost_for_s

        self.initialized = False
        return "LOST", self.x[:3].copy(), np.zeros(3), 0.0, lost_for_s
