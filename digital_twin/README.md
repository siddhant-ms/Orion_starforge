# Taurus Real-Time 3D Digital Twin

Real-time 3D digital twin of a tracked physical object (single yellow ball, configurable dimensions) observed by a moving 2-axis pan-tilt camera mounted on a Raspberry Pi 4B (future RC car base via `PoseProvider`).

## Modular Build Order
- [x] **Step 1 (Current):** Standalone Three.js Digital Twin block with **simulated 3D object data** (no hardware needed) — black void, real-scale mesh, GPU particle streamlines, Turbo-colored fading speed ribbon, velocity vector arrow, bloom, pan-tilt camera model & view cone, Orbit / Follow / Top-Down views, HUD with latency readout, and `config.json`.
- [ ] **Step 2:** Chessboard camera calibration tool at exact Pi streaming resolution & sensor mode (`1280x720`, `1536x864` sensor crop).
- [ ] **Step 3:** Custom MJPEG stream with per-frame sensor timestamp + estimated pan/tilt angle headers, swappable detector & depth estimator interface, verified against a tape measure.
- [ ] **Step 4:** Full coordinate transform chain (`camera -> tilt -> pan -> base -> world` with `PoseProvider`), verifying a static object stays still while panning/tilting.
- [ ] **Step 5:** 3D world-space Kalman filter (higher depth noise, outlier rejection, 0.5 s prediction + fade on lost detection).
- [ ] **Step 6:** Powerbank-safe single-servo-at-a-time auto-tracking (`±45°` start limits) + final visual polish.

## Running Step 1 (Simulated Digital Twin — No Hardware Required)

From PowerShell in `E:\Projects\Taurus_starforge`:

```powershell
# Using the CLI helper:
. .\taurus_cli.ps1
run twin_sim

# Or directly:
.\.venv\Scripts\python.exe digital_twin\sim_server.py
```

Open **http://127.0.0.1:8002** in your browser.

### What to Verify in Step 1
1. **Separate Digital Twin block** rendering at **60 FPS** in a pure black void (receives numbers-only JSON at 30 Hz over `ws://127.0.0.1:8002/ws` with smooth client interpolation).
2. **Real-scale 3D yellow ball** (`Ø 0.0762 m`), **GPU particle streamlines** flowing opposite velocity (length/density/turbulence scale with speed), **Turbo-colored fading ribbon trail**, **3D velocity arrow**, and **bloom**.
3. **Animated Pan-Tilt Camera Rig & View Frustum** tracking the simulated ball with measured kinematics offsets from `config.json`.
4. **Camera views** (`1` Orbit, `2` Follow, `3` Top-Down) and **Simulation modes**:
   - `3D Free Motion` — smooth non-planar 3D trajectory (varies X, Y, Z & speed continuously).
   - `Toss & Bounce` — high-speed 3D parabolic arcs to stress-test Turbo speed colors and streamline turbulence.
   - `Static Ball + Panning Rig` — proves the object stays anchored in world space while the camera frustum sweeps across it.
   - `Trigger 0.5s Loss` — tests `PREDICTING` (0.5 s fade) → `LOST` → automatic re-acquisition.
5. **HUD Telemetry:** Speed (`m/s`), Velocity `Vx/Vy/Vz`, Distance (`m`), Real Dimensions, Render FPS, Update FPS, Capture-to-Screen Latency (`ms`), and Tracking Status.
