# Taurus Simulation & Real-Time 3D Digital Twin — Codebase Guide

This document explains every file included in `taurus_simulation_digital_twin.zip`, how the **simulation** and **live 3D digital twin** subsystems work end-to-end, how data flows across components, and how to run each mode.

---

## 1. High-Level Architecture

The Taurus Digital Twin mirrors a physical tracked target (a 3-inch / `0.0762 m` yellow sphere) in real-scale 3D metric world space observed by a 2-axis pan-tilt camera rig mounted on a Raspberry Pi 4B (with a `PoseProvider` hook ready for a mobile RC car base).

```
┌────────────────────────────────────────────────────────────────────────────┐
│ MODE A: STANDALONE SIMULATION (No Hardware)                                │
│  digital_twin/sim_server.py                                                │
│   └─ SimulatedObjectWorld (free_3d | toss_arcs | static_pan + dropout)     │
│        └─ 30 Hz numbers-only JSON over WS /ws                              │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │
┌───────────────────────────────────────┼────────────────────────────────────┐
│ MODE B: LIVE HARDWARE DIGITAL TWIN    │                                    │
│  cam_stream.py (Raspberry Pi 4B)      │                                    │
│   ├─ Picamera2 hardware MJPEG (:7123/stream.mjpg)                          │
│   │   └─ Injects X-Timestamp-Ms, X-Pan-Deg, X-Tilt-Deg per frame           │
│   └─ ServoGimbalDriver + UDP :7124 (GPIO 12 pan / GPIO 13 tilt)            │
│                 │                     │                                    │
│                 ▼                     │                                    │
│  digital_twin/live_twin_server.py     │                                    │
│   ├─ CustomPiStreamReader (pipeline.py) — newest-frame-only header parser  │
│   ├─ YellowBallDetector (taurus/vision/yellow_detector.py)                 │
│   ├─ PinholeBallDepthEstimator (pipeline.py) — camera-frame (X, Y, Z)      │
│   ├─ camera_to_world + PoseProvider (pipeline.py) — rig kinematic chain    │
│   ├─ WorldKalmanFilter3D (pipeline.py) — 6-state anisotropic world KF      │
│   ├─ AsyncPiServoSender (taurus/tracking/boundary_tracker.py) — UDP :7124  │
│   └─ Numbers-only JSON broadcast over WS /ws (+ optional /preview_feed)    │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3D DIGITAL TWIN FRONTEND (Browser — 60 FPS)                                │
│  digital_twin/frontend/index.html + twin_scene.js                          │
│   ├─ Pure black void + ACES Filmic tone mapping + UnrealBloomPass          │
│   ├─ 60 FPS state interpolation + velocity extrapolation between packets   │
│   ├─ Real-scale 3D yellow sphere + floor drop-line & shadow ring           │
│   ├─ Hierarchical pan-tilt camera rig mesh + 16:9 view frustum cone        │
│   ├─ 3D velocity vector arrow & fading Turbo-colored speed ribbon trail    │
│   ├─ Adaptive GPU particle streamlines flowing opposite object velocity    │
│   └─ Orbit (1) / Follow (2) / Top-Down (3) views + telemetry/latency HUD   │
└────────────────────────────────────────────────────────────────────────────┘
```

In addition to the dedicated `digital_twin/` system, the archive includes the earlier split-screen **3D FPV Live + Synthetic Mock Simulator** (`backend/live_3d_server.py` and `backend/fpv_viewer.html`), which can render synthetic 3D balls (`--source mock`) or live Pi frames alongside a 3D first-person view.

---

## 2. File-by-File Breakdown

### A. Core Digital Twin & Simulation (`digital_twin/`)

#### `digital_twin/config.json`
Single source of truth for both the simulated and live digital twin servers:
- **`object`**: Target name (`yellow_ball`), shape (`sphere`), real diameter (`0.0762 m`), hex color (`#ffe600`), and HSV/shape thresholds for `YellowBallDetector`.
- **`camera`**: Pi hostname (`pihost.local`), stream/servo ports (`7123` / `7124`), resolution (`1280x720`), sensor mode (`1536x864`), fixed focus (`1.0` dioptre), vertical FOV (`67.0°`), and pinhole intrinsics (`fx`, `fy`, `cx`, `cy`, `dist_coeffs`).
- **`rig_kinematics`**: Physical link offsets (`base_to_pan_m`, `pan_to_tilt_m`, `tilt_to_camera_m`), GPIO pin mapping (pan GPIO 12 / pin 32, tilt GPIO 13 / pin 33), safe start angle limits (`[-45°, 45°]`), pulse width bounds, estimated slew speed (`240 deg/s`), and safety rules (`deadband_deg`, `max_step_deg`, `move_one_servo_at_a_time`).
- **`kalman`**: Process noise (`process_noise_pos`, `process_noise_vel`), anisotropic measurement noise (`meas_noise_xy_m = 0.012 m`, `meas_noise_depth_m = 0.065 m`), Mahalanobis outlier gate (`4.0`), and maximum dropout prediction window (`predict_max_lost_s = 0.5 s`).
- **`visuals`**: GPU particle budget (`320–1400`), ribbon trail length (`90` points), `UnrealBloomPass` parameters, and Turbo colormap speed ceiling (`3.0 m/s`).
- **`server`**: Default bind host (`127.0.0.1`), port (`8002`), and simulation tick rate (`30 Hz`).

#### `digital_twin/sim_server.py`
Hardware-free FastAPI + WebSocket simulation server that emits the **exact same numbers-only JSON telemetry schema** as the live Pi server at 30 Hz.
- **`SimulatedObjectWorld`**:
  - Implements three analytic 3D trajectories in right-handed Three.js world coordinates (`+X` right, `+Y` up with floor at `y = 0`, `-Z` forward from the rig base at `(0, 0, 0)`):
    1. `free_3d` — Continuous non-planar 3D figure-8 + vertical wave + depth sweep with exact analytic velocity.
    2. `toss_arcs` — Repeating 3D parabolic toss arcs alternating launch sides in `X` and `Z` under tabletop-scale gravity to stress-test Turbo speed colors and streamline turbulence.
    3. `static_pan` — Keeps the ball fixed at `[0.18, 0.42, -1.45]` while sweeping pan (`±40°`) and tilt (`±14°`) to verify world-frame anchoring during rig motion.
  - **Dropout simulation (`trigger_loss`)**: Freezes velocity and transitions `TRACKING` → `PREDICTING` (constant-velocity coasting with decaying confidence for up to `0.5 s`) → `LOST` → automatic re-acquisition.
  - **Servo slew model**: Computes target pan/tilt angles toward the ball, clamps to `safe_start_limits_deg`, and rate-limits motion by `estimated_speed_deg_per_s`.
- **Endpoints**:
  - `GET /` — Serves `digital_twin/frontend/index.html` (static assets mounted at `/static`).
  - `GET /api/config` — Returns `config.json`.
  - `GET /api/state` — Steps and returns a single telemetry snapshot.
  - `POST /api/sim` — Controls `mode`, `speed_scale` (`0.2–2.5`), and `trigger_loss`.
  - `WS /ws` — Streams telemetry JSON at `sim_update_hz`; also responds to `ping` (for client RTT latency calculation) and `sim` control messages.

#### `digital_twin/pipeline.py`
Reusable real-time tracking, kinematics, and estimation library shared by the live digital twin:
- **`CustomPiStreamReader` & `FramePacket`**:
  - Raw TCP/HTTP multipart MJPEG parser (`TCP_NODELAY`) that reads `--FRAME` boundaries and extracts custom headers (`X-Timestamp-Ms`, `X-Pan-Deg`, `X-Tilt-Deg`) that `cv2.VideoCapture` discards.
  - Uses a single-slot condition variable (`wait_next`) so the consumer always processes the **newest** frame with zero stale-frame queue buildup, and automatically reconnects on disconnect.
- **`DepthEstimator` (ABC) & `PinholeBallDepthEstimator`**:
  - Swappable interface converting a 2D ball detection `(center_x, center_y, radius)` into camera-frame 3D coordinates `(x_cam, y_cam, z_cam)` and Euclidean distance:
    - `depth = clamp((f_avg * diameter_m) / (2 * radius), min_depth_m, max_depth_m)`
    - `x_cam = ((cx - cx0) * depth) / fx`, `y_cam = -((cy - cy0) * depth) / fy`, `z_cam = -depth`
- **`PoseProvider` (ABC) & `IdentityPoseProvider`**:
  - Abstraction returning `(base_pos_world, base_rot_matrix)` at a given timestamp. Defaults to a stationary identity pose and is designed to be swapped with RC car wheel-odometry / IMU / visual-odometry later without changing downstream math.
- **`camera_to_world()`**:
  - Executes the exact kinematic transform chain `camera -> tilt -> pan -> base -> world` matching `twin_scene.js`:
    - Applies `tilt_to_camera_m` (`-z_forward`), tilts around `+X` by `+tilt_deg`, translates by `pan_to_tilt_m`, pans around `+Y` by `-pan_deg`, translates by `base_to_pan_m`, and applies `base_rot` + `base_pos`.
  - Returns `(p_world, R_cam_to_world, cam_origin_world)`.
- **`WorldKalmanFilter3D`**:
  - 6-state `[x, y, z, vx, vy, vz]` constant-velocity Kalman filter operating in **world coordinates** using real frame-to-frame `dt`.
  - **Anisotropic noise model**: Projects higher optical-axis depth noise (`R_cam = diag(r_xy², r_xy², r_depth²)`) into world coordinates via `R_world = R_cam_to_world @ R_cam @ R_cam_to_worldᵀ`.
  - **Outlier rejection & fast re-lock**: Rejects single-frame jumps whose squared Mahalanobis distance exceeds `outlier_gate²`; if 3 consecutive outliers occur, re-initializes cleanly on the new measurement to handle genuine sudden movement.
  - **Lost-target state machine**: Predicts forward up to `predict_max_lost_s` (`0.5 s`) with linearly decaying confidence (`PREDICTING`), then resets and reports `LOST`.

#### `digital_twin/live_twin_server.py`
End-to-end live hardware FastAPI + WebSocket server driving the 3D Digital Twin from the Raspberry Pi camera:
- **`WebSocketHub`**: Thread-safe fan-out broadcaster bridging the synchronous CV worker thread to AsyncIO WebSocket clients with a `0.25 s` per-client send timeout.
- **`LiveDigitalTwinRuntime`**:
  - Connects `CustomPiStreamReader` → `cv2.imdecode` → `YellowBallDetector` → `PinholeBallDepthEstimator` → `camera_to_world` → `WorldKalmanFilter3D`.
  - **Powerbank-safe auto-tracking (`_maybe_auto_track`)**: Disabled by default; when enabled, computes yaw/pitch pixel errors, applies `deadband_deg` and `max_step_deg`, alternates moving **one servo at a time** at `≤ 12.5 Hz` to avoid SG90 voltage brownouts, and sends UDP `delta` commands via `AsyncPiServoSender`.
  - **Live calibration & tuning**: `calibrate_at_1m()` recalculates `fx`/`fy` from the current ball radius held at `1.0 m`; `update_hsv()` updates HSV bounds live without restart.
  - **Zero-overhead optional preview**: Only resizes, annotates, and encodes `/preview_feed` (`320x180` JPEG) when at least one browser client actively opens the preview toggle.
- **Endpoints**: `GET /`, `GET /api/config`, `GET /api/state`, `POST /api/control`, `GET /preview_feed`, `WS /ws`.

#### `digital_twin/frontend/twin_scene.js`
Standalone, embeddable Three.js rendering module (`DigitalTwinViewport` class + `turboColor()` helper):
- **Renderer & Post-Processing**: Pure black (`#000000`) WebGL scene with ACES Filmic tone mapping, `EffectComposer` + `RenderPass` + `UnrealBloomPass` + `OutputPass`, minimal key/rim lighting, and a `ResizeObserver`.
- **Reference Environment**: Faint `6 m × 6 m` metric floor grid at `y = 0`, `1 m / 2 m / 3 m` concentric distance rings around the rig base, and origin world axes (`0.35 m`).
- **Pan-Tilt Rig & View Frustum**: Hierarchical `THREE.Group` chain (`rigBaseGroup -> rigPanGroup -> rigTiltGroup -> rigCameraGroup`) built from `config.json` link offsets, complete with base plinth, pan housing, Pi Camera board + lens mesh, wireframe + translucent 16:9 FOV frustum cone (`2.6 m` depth), and optical center ray.
- **60 FPS Interpolation**: Smoothly extrapolates velocity (`0.65 × sinceRecvS`) and exponentially lerps position, velocity, and pan/tilt angles between 30 Hz WebSocket updates. Fades object opacity and dims emissive glow during `PREDICTING`, hiding the mesh when `LOST`.
- **Visualizations (Zero Per-Frame Allocations)**:
  - **3D Velocity Arrow**: Oriented along velocity with speed-scaled length and Google Turbo coloring.
  - **Fading Speed Ribbon Trail**: Custom GLSL shader (`RIBBON_VERTEX_SHADER` / `RIBBON_FRAGMENT_SHADER`) rendering a camera-billboarded additive ribbon from a recycled ring buffer, tapered and colored per-sample via `turboColor(speed / speedColorMax)`.
  - **GPU Particle Streamlines**: Custom GLSL point-glow shader (`STREAMLINE_VERTEX_SHADER` / `STREAMLINE_FRAGMENT_SHADER`) spawning particles around the ball's leading hemisphere and advecting them opposite velocity (`-v̂`) with speed-scaled sinusoidal wake turbulence. Dynamically scales `activeParticleCap` down if render FPS drops below `50` and back up above `57`.
- **Camera Modes**: `orbit` (`OrbitControls`), `follow` (smooth chase camera behind/above the ball), and `top` (overhead `y = 4.4 m` tactical view).

#### `digital_twin/frontend/index.html`
Browser UI hosting `DigitalTwinViewport`:
- **HUD Overlays**: Live telemetry card (status pill, speed, velocity vector, world position, distance, real & pixel diameter, pan/tilt angles), camera view buttons (bound to keys `1`, `2`, `3`), and performance footer (Render FPS, WebSocket update Hz, capture-to-screen latency combining server `pipeline_ms` + WS `ping`/`pong` half-RTT, active particle count).
- **Control Sidebar**: Live gimbal toggles (Auto-Track, Center, Reset Kalman Filter, Invert Pan/Tilt), 1-meter depth calibration button, live HSV sliders (`Hue Min/Max`, `Sat Min`, `Val Min`), Turbo speed colormap legend, Clear Trail button, and Optional Pi Preview PiP toggle.
- *Note*: Both `sim_server.py` and `live_twin_server.py` serve this frontend; when running `sim_server.py`, simulation modes (`free_3d`, `toss_arcs`, `static_pan`), `speed_scale`, and `trigger_loss` can be switched via `POST /api/sim` or by sending `{"type": "sim", ...}` over `/ws`.

#### `digital_twin/README.md`
Original modular 6-step build checklist and Step 1 simulation verification guide.

---

### B. Shared Vision, Config & Servo Modules (`taurus/`)

#### `taurus/config.py`
Dataclasses (`YellowDetectorConfig`, `ProvisionalConfig`, and factory `provisional_config()`) holding default HSV bounds, strict circularity/solidity/extent/fill-ratio thresholds, ball geometry (`0.0762 m`), focal length scaling helper `focal_px_for_width()`, Pi ports, and boundary-tracking gimbal parameters.

#### `taurus/vision/yellow_detector.py`
`YellowBallDetector` and `BallDetection`:
- Applies Gaussian blur → BGR-to-HSV conversion → `cv2.inRange` yellow mask → morphological open + close → external contour extraction.
- Filters out non-spherical false positives using **six geometric checks**: minimum area, circularity (`4πA/P²`), convex-hull solidity, bounding-box extent range, aspect ratio, enclosing-circle radius bounds, and enclosing-circle fill ratio.
- Computes moment centroid and blended radius (`0.5 × minEnclosingCircle + 0.5 × equivalent_radius`), then assigns persistent track IDs (`BALL_<id>_YELLOW`) via nearest-neighbor matching with exponential moving average (EMA) smoothing and TTL expiration.

#### `taurus/vision/visualization.py`
`draw_detections()` annotates BGR frames with center crosshairs, primary/secondary detection rings, tracking vector line, optional depth labels, and a yellow-ball count badge. Used by `live_twin_server.py` for `/preview_feed` and by `backend/live_3d_server.py` for `/video_feed`.

#### `taurus/tracking/boundary_tracker.py`
- **`AsyncPiServoSender`**: Thread-safe fire-and-forget UDP JSON sender targeting `pihost.local:7124` with DNS caching and ack tracking (imported directly by `live_twin_server.py`).
- **`classify_boundary_zone()` & `BoundaryPanTiltController`**: Margin-based and frame-exit pursuit pan-tilt controller used by the tracking pipeline and validated by unit tests.

---

### C. Raspberry Pi Edge Node (`cam_stream.py`)

Runs directly on the Raspberry Pi 4B (zero computer vision runs on the Pi):
- **`Picamera2` + `MJPEGEncoder`**: Captures hardware-encoded `1280×720` MJPEG at 24 FPS (9 Mbps) from the full `2304×1296` wide sensor crop with configurable manual focus and optional exposure/AWB lock.
- **`LatestFrameBuffer` & `StreamHandler`**: Stores only the newest JPEG alongside its timestamp and current servo angles, and streams `/stream.mjpg` with `X-Timestamp-Ms`, `X-Pan-Deg`, and `X-Tilt-Deg` headers on every `--FRAME` boundary. Also exposes `GET /`, `GET /health`, `GET /servo`, and `POST /servo`.
- **`ServoGimbalDriver` & `ServoUDPListener`**: Receives JSON commands (`delta`, `set`, `center`, `ping`) on UDP `:7124` and smoothly slews BCM GPIO 12 (pan) / GPIO 13 (tilt) servos (or `mock` / `pca9685` backends) with single-servo-at-a-time sequencing and automatic PWM detach after idle (`0.35 s`) to eliminate jitter and powerbank brownouts.

---

### D. Split-Screen 3D FPV Dashboard & Synthetic Mock Simulator (`backend/`)

#### `backend/live_3d_server.py` & `backend/fpv_viewer.html`
An alternate split-screen FastAPI + Three.js dashboard (`http://127.0.0.1:8001`) that displays live annotated video on the left and a 3D FPV view on the right:
- Supports three frame sources: `--source pi` (live Pi MJPEG), `--source webcam`, and `--source mock` (a built-in synthetic 3D simulator rendering two smooth 3-inch yellow spheres projected through a pinhole camera onto a grid canvas, which are then fed through the real `YellowBallDetector` and 3D projection pipeline).
- Includes closed-loop PD pan/tilt tracking, 1.0 m focal-length calibration, depth rings, and WebSocket telemetry (`ws://127.0.0.1:8001/ws`).

---

### E. Dependencies & Unit Tests (`requirements.txt`, `tests/`)

- **`requirements.txt` & `backend/requirements.txt`**: Python dependencies (`fastapi`, `uvicorn`, `websockets`, `numpy`, `opencv-python`, `pydantic`, etc.).
- **`tests/test_yellow_detector.py`**: Unit tests validating HSV + shape filtering, rejection of non-circular shapes, and persistent entity ID tracking.
- **`tests/test_boundary_tracker.py`**: Unit tests validating boundary zone classification and exit-pursuit pan/tilt trigger generation.

---

## 3. How to Run

After extracting the ZIP archive and installing dependencies (`pip install -r requirements.txt`):

### 1. Run Standalone 3D Digital Twin Simulation (No Hardware Required)
```bash
python digital_twin/sim_server.py --host 127.0.0.1 --port 8002
```
Open **http://127.0.0.1:8002** in your browser. Use keys `1` (Orbit), `2` (Follow), `3` (Top-Down).

To switch simulation modes or trigger a 0.5 s tracking dropout while `sim_server.py` is running:
```bash
# Switch mode: "free_3d", "toss_arcs", or "static_pan"
curl -X POST http://127.0.0.1:8002/api/sim -H "Content-Type: application/json" -d "{\"mode\": \"toss_arcs\", \"speed_scale\": 1.2}"

# Trigger simulated 0.5s Kalman prediction -> LOST -> re-acquisition
curl -X POST http://127.0.0.1:8002/api/sim -H "Content-Type: application/json" -d "{\"trigger_loss\": true}"
```

### 2. Run Live Hardware 3D Digital Twin (with Raspberry Pi)
On the Raspberry Pi:
```bash
python3 cam_stream.py
# Or without moving servos:
python3 cam_stream.py --servo-backend mock
```
On the host PC:
```bash
python digital_twin/live_twin_server.py --pi-host pihost.local --host 127.0.0.1 --port 8002
```
Open **http://127.0.0.1:8002** in your browser.

### 3. Run Split-Screen 3D FPV Synthetic Simulator (No Hardware Required)
```bash
python backend/live_3d_server.py --source mock --host 127.0.0.1 --port 8001
```
Open **http://127.0.0.1:8001** in your browser.

### 4. Run Unit Tests
```bash
python tests/test_yellow_detector.py -v
python tests/test_boundary_tracker.py -v
```
