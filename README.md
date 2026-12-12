# Orion Starforge (Taurus Vision & 3D Digital Twin)

A split-compute computer vision, hand-gesture target locking, autonomous 2-axis pan-tilt gimbal tracking, and real-time 3D digital twin system built for a **Raspberry Pi 4B** edge node and a **host PC**.

## Architecture

The system splits hardware I/O and heavy vision/3D computation across two machines over the local network:

```text
Raspberry Pi 4B (Edge Node — cam_stream.py, managed via SSH)
  ├── Pi Camera Module 3 Wide (Picamera2 hardware MJPEG @ 1280x720)
  │     └── HTTP :7123 (/stream.mjpg, /health) with X-Timestamp-Ms, X-Pan-Deg, X-Tilt-Deg headers
  └── 2-Axis Pan-Tilt Gimbal (GPIO 12 Pan / GPIO 13 Tilt)
        └── Low-latency UDP :7124 & HTTP POST /servo command receiver
              ▲
              │  MJPEG Stream (:7123) / UDP Servo Triggers (:7124)
              ▼
Host PC (Vision, Gesture Control, Dashboards & 3D Digital Twin)
  ├── taurus/                     Core yellow-ball detection, hand gestures & boundary pan-tilt control
  ├── backend/                    Real-time web dashboard, gesture tracker & 3D FPV viewer
  └── digital_twin/               60 FPS Three.js real-scale 3D digital twin (live & simulated modes)
```

### Hardware Wiring (Raspberry Pi 4B)

| Axis | BCM GPIO | Physical Pin | Power / Ground |
| --- | --- | --- | --- |
| **Pan Servo** (base) | `GPIO 12` | Pin `32` | 5V Pin `2`, GND Pin `6` |
| **Tilt Servo** (top) | `GPIO 13` | Pin `33` | 5V Pin `4`, GND Pin `34` |

## Repository Structure

```text
.
├── cam_stream.py                   # Raspberry Pi edge streamer + GPIO 12/13 servo server
├── taurus_cli.ps1                  # PowerShell workflow launcher (run / stop helpers)
├── requirements.txt                # Host PC Python dependencies
├── SIMULATION_AND_DIGITAL_TWIN.md  # Deep-dive guide to simulation & live 3D digital twin
├── taurus/
│   ├── config.py                   # Central camera, HSV detector, gimbal & networking config
│   ├── vision/
│   │   ├── yellow_detector.py      # HSV + circularity/solidity yellow-ball detector & tracker
│   │   ├── hand_gestures.py        # MediaPipe dual-hand gesture engine
│   │   └── visualization.py        # Frame annotation utilities
│   └── tracking/
│       └── boundary_tracker.py     # Boundary-exit pan-tilt controller & async UDP servo sender
├── backend/
│   ├── realtime_dashboard.py       # Live tracking, gesture & pan-tilt calibration server (:8001)
│   ├── realtime_dashboard.html     # Dashboard frontend UI
│   ├── gesture_ball_tracker.py     # Dual-pane OpenCV tracker (Pi feed + webcam hand lock)
│   ├── live_3d_server.py           # Split-screen live MJPEG + 3D FPV FastAPI server
│   ├── fpv_viewer.html             # 3D FPV frontend viewer
│   └── requirements.txt            # Minimal backend dependency list
├── digital_twin/
│   ├── config.json                 # Shared intrinsics, rig kinematics, Kalman & visual settings
│   ├── pipeline.py                 # MJPEG header reader, pinhole depth, kinematics & 3D Kalman filter
│   ├── sim_server.py               # Hardware-free 3D digital twin simulation server (:8002)
│   ├── live_twin_server.py         # Live Pi-driven 3D digital twin server
│   ├── frontend/                   # Three.js black-void 3D twin (index.html, twin_scene.js)
│   └── README.md                   # Digital twin milestones & verification checklist
├── scripts/
│   └── pi_ctl.py                   # SSH/SFTP deploy & control helper for the Raspberry Pi node
├── models/
│   └── hand_landmarker.task        # MediaPipe HandLandmarker model
└── tests/                          # Unit tests for detector, boundary tracker & dashboard
```

## Setup

### 1. Host PC Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Raspberry Pi SSH Configuration

`scripts/pi_ctl.py` deploys `cam_stream.py` over SFTP and starts/stops the edge node via SSH. Configure your Pi connection via environment variables (defaults shown):

```powershell
$env:TAURUS_PI_HOST = "pihost.local"
$env:TAURUS_PI_USER = "sidd8080"
$env:TAURUS_PI_PASS = "<your-pi-password>"
```

On the Raspberry Pi, ensure `picamera2` and your servo GPIO dependencies are installed, or run `cam_stream.py --servo-backend mock` for dry-run testing without motor movement.

## Usage

### PowerShell CLI Helpers

Load `taurus_cli.ps1` once per PowerShell session:

```powershell
. .\taurus_cli.ps1
```

Common commands:

- `run twin_sim` — Start the standalone simulated 3D Digital Twin at `http://127.0.0.1:8002` (no hardware required)
- `run pi_node` — Sync `cam_stream.py` via SSH/SFTP and start the Pi camera + GPIO 12/13 servo server
- `run pi_mock` — Sync and start the Pi camera with mock servos (no motor movement)
- `run dashboard` — Start the Real-Time Tracking & Pan-Tilt Calibration Dashboard at `http://127.0.0.1:8001`
- `run cam_n_pantilt` — Start Pi node, run servo self-test, and launch the live gesture & boundary-exit tracker
- `run all` — Launch Pi node, 3D FPV dashboard, and live gesture tracker together
- `run test_servos` / `run center` — Test or center the Pi pan-tilt gimbal
- `run status` — Print Pi `/health` status and running local Python processes
- `run tests` — Run the unit test suite
- `stop pc` / `stop pi` / `stop all` — Stop local processes and/or the Raspberry Pi node

### Running Components Directly

```powershell
# Simulated 3D Digital Twin (no Pi needed) -> http://127.0.0.1:8002
.\.venv\Scripts\python.exe digital_twin\sim_server.py

# Live Hardware 3D Digital Twin
.\.venv\Scripts\python.exe digital_twin\live_twin_server.py

# Real-Time Calibration & Tracking Dashboard -> http://127.0.0.1:8001
.\.venv\Scripts\python.exe backend\realtime_dashboard.py --pi-host pihost.local --port 8001

# Live Gesture Lock + Boundary-Exit Tracker
.\.venv\Scripts\python.exe backend\gesture_ball_tracker.py --pi-host pihost.local

# Raspberry Pi Edge Node Management (via SSH)
.\.venv\Scripts\python.exe scripts\pi_ctl.py start
.\.venv\Scripts\python.exe scripts\pi_ctl.py status
.\.venv\Scripts\python.exe scripts\pi_ctl.py stop
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Documentation

- [SIMULATION_AND_DIGITAL_TWIN.md](SIMULATION_AND_DIGITAL_TWIN.md) — End-to-end architecture, kinematic transform chain, 3D Kalman filter, and WebSocket telemetry specification.
- [digital_twin/README.md](digital_twin/README.md) — Modular digital twin roadmap and verification steps.
