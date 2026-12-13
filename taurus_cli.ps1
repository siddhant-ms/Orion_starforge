# Taurus Starforge PowerShell Command Helpers
# Load once per PowerShell session:
#   cd E:\Projects\Taurus_starforge
#   . .\taurus_cli.ps1

$script:TaurusRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$script:VenvPy     = Join-Path $script:TaurusRoot ".venv\Scripts\python.exe"
$script:PiHost     = if ($env:TAURUS_PI_HOST) { $env:TAURUS_PI_HOST } else { "pihost.local" }
$script:DashPort   = 8001

function _EnsurePiRunning {
    param([switch]$MockServos)
    $ok = $false
    try {
        $resp = Invoke-RestMethod -Uri "http://$($script:PiHost):7123/health" -TimeoutSec 2 -ErrorAction Stop
        if ($resp.ok) { $ok = $true }
    } catch {}
    if (-not $ok) {
        $mode = if ($MockServos) { "start-mock" } else { "start" }
        Write-Host "[Taurus] Pi node not responding — starting on $($script:PiHost) ($mode)..." -ForegroundColor Cyan
        & $script:VenvPy (Join-Path $script:TaurusRoot "scripts\pi_ctl.py") $mode
    } else {
        Write-Host "[Taurus] Pi node already live at http://$($script:PiHost):7123 (servo=$($resp.servo.backend))" -ForegroundColor Green
    }
}

function run {
    <#
    .SYNOPSIS
      One-word launcher for Taurus systems and sequential test workflows.
    .EXAMPLE
      run cam_n_pantilt
      run all
      run dashboard
      run tests
    #>
    param(
        [Parameter(Position = 0)]
        [string]$Target = "help"
    )

    switch ($Target.ToLower()) {
        "pi_node" {
            & $script:VenvPy (Join-Path $script:TaurusRoot "scripts\pi_ctl.py") start
        }
        "pi_mock" {
            & $script:VenvPy (Join-Path $script:TaurusRoot "scripts\pi_ctl.py") start-mock
        }
        "tracker" {
            & $script:VenvPy (Join-Path $script:TaurusRoot "backend\gesture_ball_tracker.py") --pi-host $script:PiHost
        }
        "tracker_autolock" {
            & $script:VenvPy (Join-Path $script:TaurusRoot "backend\gesture_ball_tracker.py") --pi-host $script:PiHost --auto-lock
        }
        "stable_tracker" {
            & $script:VenvPy (Join-Path $script:TaurusRoot "backend\stable_ball_tracker.py") --pi-host $script:PiHost
        }
        "sync_tilt_test" {
            & $script:VenvPy (Join-Path $script:TaurusRoot "scripts\pi_ctl.py") sync-tilt-test
        }
        "cam_n_pantilt" {
            Write-Host "=== [1/3] Ensuring Pi Camera + GPIO 12/13 Servos are running ===" -ForegroundColor Cyan
            _EnsurePiRunning
            Write-Host "=== [2/3] Running live servo self-test (TOP_RIGHT -> CENTER) ===" -ForegroundColor Cyan
            & $script:VenvPy (Join-Path $script:TaurusRoot "scripts\pi_ctl.py") test-servos
            Write-Host "=== [3/3] Launching Live Pi Yellow Ball + Gesture Lock + Boundary-Exit Tracker ===" -ForegroundColor Cyan
            & $script:VenvPy (Join-Path $script:TaurusRoot "backend\gesture_ball_tracker.py") --pi-host $script:PiHost
        }
        "dashboard" {
            Write-Host "[Taurus] Starting Real-Time Tracking & Pan-Tilt Calibration Dashboard at http://127.0.0.1:$($script:DashPort)" -ForegroundColor Green
            & $script:VenvPy (Join-Path $script:TaurusRoot "backend\realtime_dashboard.py") --pi-host $script:PiHost --host 127.0.0.1 --port $script:DashPort
        }
        "dashboard_3d" {
            _EnsurePiRunning
            Write-Host "[Taurus] Starting Legacy 3D FPV Dashboard at http://127.0.0.1:$($script:DashPort)" -ForegroundColor Green
            & $script:VenvPy (Join-Path $script:TaurusRoot "backend\live_3d_server.py") --pi-host $script:PiHost --host 127.0.0.1 --port $script:DashPort
        }
        "dashboard_mock" {
            Write-Host "[Taurus] Starting 3D FPV Dashboard (MOCK BALLS) at http://127.0.0.1:$($script:DashPort)" -ForegroundColor Yellow
            & $script:VenvPy (Join-Path $script:TaurusRoot "backend\live_3d_server.py") --source mock --host 127.0.0.1 --port $script:DashPort
        }
        "twin_sim" {
            Write-Host "[Taurus] Starting Step 1 Simulated 3D Digital Twin at http://127.0.0.1:8002" -ForegroundColor Cyan
            & $script:VenvPy (Join-Path $script:TaurusRoot "digital_twin\sim_server.py") --host 127.0.0.1 --port 8002
        }
        "all" {
            Write-Host "=== [1/3] Starting / verifying Raspberry Pi Camera + GPIO 12/13 Servo Node ===" -ForegroundColor Cyan
            _EnsurePiRunning

            Write-Host "=== [2/3] Launching 3D FPV Web Dashboard in background (http://127.0.0.1:$($script:DashPort)) ===" -ForegroundColor Cyan
            Start-Process -FilePath $script:VenvPy -ArgumentList @(
                (Join-Path $script:TaurusRoot "backend\live_3d_server.py"),
                "--pi-host", $script:PiHost,
                "--host", "127.0.0.1",
                "--port", "$($script:DashPort)",
                "--no-auto-track"
            ) -WorkingDirectory $script:TaurusRoot -WindowStyle Minimized

            Start-Sleep -Seconds 1
            Write-Host ""
            Write-Host "  3D FPV Dashboard : http://127.0.0.1:$($script:DashPort)" -ForegroundColor Green
            Write-Host "  Pi Raw Camera    : http://$($script:PiHost):7123/" -ForegroundColor Green
            Write-Host "  Pi Health JSON   : http://$($script:PiHost):7123/health" -ForegroundColor Green
            Write-Host ""

            Write-Host "=== [3/3] Launching Live Gesture Lock + Boundary-Exit Pan-Tilt Tracker ===" -ForegroundColor Cyan
            Write-Host "  (Press 'q' in the video window to stop tracker, or run 'stop all' to stop everything)" -ForegroundColor DarkGray
            & $script:VenvPy (Join-Path $script:TaurusRoot "backend\gesture_ball_tracker.py") --pi-host $script:PiHost
        }
        "test_servos" {
            & $script:VenvPy (Join-Path $script:TaurusRoot "scripts\pi_ctl.py") test-servos
        }
        "center" {
            & $script:VenvPy (Join-Path $script:TaurusRoot "scripts\pi_ctl.py") center
        }
        "tests" {
            & $script:VenvPy -m unittest discover -s (Join-Path $script:TaurusRoot "tests") -v
        }
        "status" {
            Write-Host "=== Raspberry Pi Status ===" -ForegroundColor Cyan
            & $script:VenvPy (Join-Path $script:TaurusRoot "scripts\pi_ctl.py") status
            Write-Host "`n=== Local PC Taurus Processes ===" -ForegroundColor Cyan
            Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
                Where-Object { $_.CommandLine -match 'gesture_ball_tracker|live_3d_server|realtime_dashboard|sim_server|live_twin_server' } |
                Select-Object ProcessId, CommandLine | Format-Table -AutoSize
        }
        default {
            Write-Host @"
Taurus CLI Commands (run <target> | stop <target>):
  run all               Start Pi node + 3D FPV Web Dashboard (background) + Live Gesture/Pan-Tilt Tracker
  run twin_sim          Start Step 1 Simulated 3D Digital Twin block (http://127.0.0.1:8002, no hardware)
  run cam_n_pantilt     Start Pi node -> Servo self-test -> Live Yellow Ball + Gesture Lock + Pan-Tilt Tracker
  run pi_node           Sync & start Raspberry Pi camera + GPIO 12/13 servo node
  run pi_mock           Sync & start Raspberry Pi camera with mock servo backend (no motor motion)
  run tracker           Run Live Pi Yellow Ball + Hand Gesture Lock + Boundary-Exit Tracker
  run stable_tracker    Run Stable 5-State Lock-First Ball Tracker (IDLE/LOCKING/LOCKED/FOLLOWING/RETURNING)
  run sync_tilt_test    Upload manual GPIO13 tilt test script to Raspberry Pi
  run tracker_autolock  Run Live Pi Yellow Ball + Boundary-Exit Tracker in hands-free Auto-Lock mode
  run dashboard         Run 3D FPV + Live Feed Web Dashboard (http://127.0.0.1:8001)
  run dashboard_mock    Run 3D FPV Web Dashboard with synthetic moving yellow balls
  run test_servos       Send gentle TOP_RIGHT (+10 pan, +8 tilt) test trigger to Pi, then center
  run center            Center Pi pan/tilt servos to (0, 0)
  run tests             Run all unit tests (yellow ball detector + boundary exit triggers)
  run status            Show Pi health JSON and running local Taurus processes

  stop pc               Stop all local PC Taurus processes (tracker + 3D dashboard)
  stop pi               Stop cam_stream.py on the Raspberry Pi
  stop all              Stop BOTH local PC processes AND Raspberry Pi node
"@ -ForegroundColor White
        }
    }
}

function stop {
    <#
    .SYNOPSIS
      Cleanly stop Taurus PC processes, Raspberry Pi node, or everything.
    .EXAMPLE
      stop pc
      stop pi
      stop all
    #>
    param(
        [Parameter(Position = 0)]
        [string]$Target = "all"
    )

    if ($Target -in @("pc", "all")) {
        $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
            Where-Object { $_.CommandLine -match 'gesture_ball_tracker|live_3d_server|realtime_dashboard|stable_ball_tracker|sim_server|live_twin_server' }
        if ($procs) {
            foreach ($p in $procs) {
                Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
                Write-Host "[Taurus] Stopped PC PID $($p.ProcessId)" -ForegroundColor Yellow
            }
        } else {
            Write-Host "[Taurus] No local PC Taurus processes running." -ForegroundColor DarkGray
        }
    }

    if ($Target -in @("pi", "all")) {
        & $script:VenvPy (Join-Path $script:TaurusRoot "scripts\pi_ctl.py") stop
    }
}

Write-Host "[Taurus CLI loaded] Type 'run help' to list commands, 'run all' to launch everything, or 'stop all' to stop." -ForegroundColor Green
