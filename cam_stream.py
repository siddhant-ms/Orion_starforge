"""Raspberry Pi 4B thin edge node: high-speed MJPEG camera streamer + GPIO 12/13 pan-tilt servo receiver.

Responsibilities on the Pi (NO computer vision runs here):
  1. Capture hardware-encoded MJPEG video from Pi Camera Module 3 Wide via Picamera2
     at 1280x720 @ 24 FPS (9 Mbps, full 2304x1296 wide sensor FOV, manual focus)
     and serve latest-frame-wins MJPEG on HTTP :7123 (/stream.mjpg).
  2. Listen for low-latency JSON pan/tilt trigger commands from the host PC on
     UDP :7124 (and HTTP POST /servo on :7123) and smoothly drive the 2-axis gimbal:
       Pan servo  (base): Orange signal -> pin 32 / BCM GPIO12 (5V pin 2, GND pin 6)
       Tilt servo (top):  Orange signal -> pin 33 / BCM GPIO13 (5V pin 4, GND pin 34)

Usage on Raspberry Pi:
  python3 cam_stream.py                              # GPIO12 pan + GPIO13 tilt active
  python3 cam_stream.py --servo-backend mock         # dry-run without driving servos
"""

from __future__ import annotations

import argparse
import io
import json
import socket
import socketserver
import threading
import time
from http import server
from threading import Condition

from libcamera import ColorSpace, Transform, controls
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput

# ── Proven camera defaults (exact 6d15f3c: 1280x720 @ 24 FPS, 9 Mbps) ────────
WIDTH, HEIGHT = 1280, 720
FPS = 24
BITRATE = 9_000_000          # try 12_000_000 to 30_000_000
PORT = 7123
SERVO_PORT = 7124

FOCUS: str | float = 1.0     # "once", "continuous", or a number in dioptres (1 / metres)
LOCK_COLOUR = False          # True = freeze exposure + white balance (fixed camera/lighting)

# ── Default GPIO wiring (BCM numbering) ──────────────────────────────────────
DEFAULT_PAN_PIN = 12         # physical pin 32
DEFAULT_TILT_PIN = 13        # physical pin 33

PAGE = """\
<html><head><title>Pi Cam 3 Wide Live</title>
<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:0;padding:12px;}
img{max-width:95vw;max-height:88vh;border:2px solid #444;}</style></head>
<body><h3>Pi 4B Camera Live Feed (Edge Node + GPIO 12/13 Gimbal)</h3><img src="/stream.mjpg" /></body></html>
"""


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "0.0.0.0"


class LatestFrameBuffer(io.BufferedIOBase):
    """Thread-safe single-slot buffer: latest camera frame + matched timestamp & servo angles."""

    def __init__(self, angle_fn=None) -> None:
        self.frame: bytes | None = None
        self.frame_seq: int = 0
        self.last_frame_ts: float = 0.0
        self.pan_deg: float = 0.0
        self.tilt_deg: float = 0.0
        self._angle_fn = angle_fn
        self.condition = Condition()

    def write(self, buf: bytes) -> int:
        now = time.time()
        pan_deg, tilt_deg = self._angle_fn() if self._angle_fn is not None else (0.0, 0.0)
        with self.condition:
            self.frame = bytes(buf)
            self.frame_seq += 1
            self.last_frame_ts = now
            self.pan_deg = pan_deg
            self.tilt_deg = tilt_deg
            self.condition.notify_all()
        return len(buf)


class ServoGimbalDriver:
    """Smooth, jitter-free, brownout-safe 2-axis pan-tilt servo driver with per-axis auto-detach."""

    def __init__(
        self,
        backend: str = "gpio",
        pan_pin: int = DEFAULT_PAN_PIN,
        tilt_pin: int = DEFAULT_TILT_PIN,
        pan_channel: int = 0,
        tilt_channel: int = 1,
        pan_limits: tuple[float, float] = (-90.0, 90.0),
        tilt_limits: tuple[float, float] = (-90.0, 90.0),
        min_pulse_ms: float = 0.5,
        max_pulse_ms: float = 2.5,
        slew_deg_per_sec: float = 90.0,
        max_accel_deg_s2: float = 240.0,
        detach_idle_s: float = 0.25,
        detach_pan_idle: bool = True,
        detach_tilt_idle: bool = True,
        home_pan_deg: float = 0.0,
        home_tilt_deg: float = 0.0,
        invert_pan: bool = False,
        invert_tilt: bool = False,
        deadband_deg: float = 0.6,
        one_servo_at_a_time: bool = True,
    ) -> None:
        self.backend = backend
        self.pwm_driver = "none"
        self.pan_pin = pan_pin
        self.tilt_pin = tilt_pin
        self.min_pulse_ms = float(min_pulse_ms)
        self.max_pulse_ms = float(max_pulse_ms)
        self.pan_limits = (float(pan_limits[0]), float(pan_limits[1]))
        self.tilt_limits = (float(tilt_limits[0]), float(tilt_limits[1]))
        self.slew_deg_per_sec = max(25.0, min(260.0, float(slew_deg_per_sec)))
        self.max_accel_deg_s2 = max(40.0, min(1200.0, float(max_accel_deg_s2)))
        self.detach_idle_s = max(0.0, float(detach_idle_s))
        self.detach_pan_idle = bool(detach_pan_idle)
        self.detach_tilt_idle = bool(detach_tilt_idle)
        self.home_pan_deg = self._clamp(home_pan_deg, self.pan_limits)
        self.home_tilt_deg = self._clamp(home_tilt_deg, self.tilt_limits)
        self.invert_pan = bool(invert_pan)
        self.invert_tilt = bool(invert_tilt)
        self.deadband_deg = max(0.2, float(deadband_deg))
        self.one_servo_at_a_time = bool(one_servo_at_a_time)

        # Logical angles (home pose on boot) and hardware trim offsets
        self.pan_deg = self.home_pan_deg
        self.tilt_deg = self.home_tilt_deg
        self.target_pan_deg = self.home_pan_deg
        self.target_tilt_deg = self.home_tilt_deg
        self._pan_vel_deg_s = 0.0
        self._tilt_vel_deg_s = 0.0
        self.pan_offset_deg = 0.0
        self.tilt_offset_deg = 0.0

        self.command_count = 0
        self.last_command_ts = 0.0
        self.last_zone: str | None = None
        now_m = time.monotonic()
        self._pan_last_move_ts = now_m
        self._tilt_last_move_ts = now_m
        self._pan_attached = False
        self._tilt_attached = False
        self._force_center = False
        self._last_log_ts = 0.0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pan_hw = None
        self._tilt_hw = None
        self._kit = None

        if backend in ("hwpwm", "gpio"):
            # 1. Prefer Linux kernel HARDWARE PWM (50 Hz on GPIO12=ch0, GPIO13=ch1) via rpi-hardware-pwm:
            #    immune to Wi-Fi/CPU scheduling jitter!
            hwpwm_ok = False
            try:
                from pathlib import Path
                from rpi_hardware_pwm import HardwarePWM

                pwm_chip = 0 if Path("/sys/class/pwm/pwmchip0").exists() else 2
                if Path(f"/sys/class/pwm/pwmchip{pwm_chip}").exists():
                    # Ensure GPIO12 (PWM0_0) & GPIO13 (PWM0_1) are actually muxed to Alt0 (a0).
                    # A typo like 'pin2=13,func=4' in config.txt leaves GPIO13 in Alt5 (SCL5),
                    # silently blocking all tilt pulses unless explicitly switched to a0.
                    try:
                        import subprocess

                        if pan_pin in (12, 13):
                            subprocess.run(["pinctrl", "set", str(pan_pin), "a0"], check=False, timeout=2)
                        if tilt_pin in (12, 13):
                            subprocess.run(["pinctrl", "set", str(tilt_pin), "a0"], check=False, timeout=2)
                    except Exception:
                        pass
                    self._pan_hw = HardwarePWM(pwm_channel=0, hz=50, chip=pwm_chip)
                    self._tilt_hw = HardwarePWM(pwm_channel=1, hz=50, chip=pwm_chip)
                    self.backend = "hwpwm"
                    self.pwm_driver = f"hw-pwm-50hz-chip{pwm_chip}"
                    hwpwm_ok = True
                    # Start completely silent with ZERO PWM pulses until an explicit move arrives!
                    print(
                        f"[Servo] HARDWARE PWM active ({self.pwm_driver}, pan=GPIO12/ch0, tilt=GPIO13/ch1, "
                        f"50Hz, idle_detach pan={self.detach_pan_idle} tilt={self.detach_tilt_idle})",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[Servo] Hardware PWM unavailable ({exc}); falling back to gpiozero", flush=True)

            if not hwpwm_ok:
                try:
                    from gpiozero import AngularServo

                    factory = None
                    try:
                        from gpiozero.pins.pigpio import PiGPIOFactory

                        factory = PiGPIOFactory()
                        self.pwm_driver = "pigpio-dma"
                    except Exception:
                        from gpiozero.pins.lgpio import LGPIOFactory

                        factory = LGPIOFactory()
                        self.pwm_driver = "lgpio"

                    self._pan_hw = AngularServo(
                        pan_pin,
                        initial_angle=None,
                        min_angle=-90.0,
                        max_angle=90.0,
                        min_pulse_width=min_pulse_ms / 1000.0,
                        max_pulse_width=max_pulse_ms / 1000.0,
                        pin_factory=factory,
                    )
                    self._tilt_hw = AngularServo(
                        tilt_pin,
                        initial_angle=None,
                        min_angle=-90.0,
                        max_angle=90.0,
                        min_pulse_width=min_pulse_ms / 1000.0,
                        max_pulse_width=max_pulse_ms / 1000.0,
                        pin_factory=factory,
                    )
                    self.backend = "gpio"
                    # Stay completely silent (initial_angle=None -> ZERO pulses) until an explicit move arrives!
                    print(
                        f"[Servo] GPIO backend active (driver={self.pwm_driver}, pan=BCM{pan_pin}/pin32, "
                        f"tilt=BCM{tilt_pin}/pin33, limits pan={self.pan_limits} tilt={self.tilt_limits})",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[Servo] GPIO init failed ({exc}); falling back to mock", flush=True)
                    self.backend = "mock"
                    self.pwm_driver = "mock"
        elif backend == "pca9685":
            from adafruit_servokit import ServoKit

            self._kit = ServoKit(channels=16)
            self._pan_hw = self._kit.servo[pan_channel]
            self._tilt_hw = self._kit.servo[tilt_channel]
            self.pwm_driver = "pca9685"
            self._apply_pan(0.0)
            self._apply_tilt(0.0)
            print(f"[Servo] PCA9685 backend active (pan=CH{pan_channel}, tilt=CH{tilt_channel})", flush=True)
        else:
            self.backend = "mock"
            self.pwm_driver = "mock"
            print("[Servo] Mock backend active", flush=True)

        self._slew_thread = threading.Thread(target=self._slew_loop, daemon=True, name="servo-slew")
        self._slew_thread.start()

    def _clamp(self, value: float, limits: tuple[float, float]) -> float:
        return max(limits[0], min(limits[1], float(value)))

    def _hw_angle(self, logical_deg: float, offset_deg: float, invert: bool = False) -> float:
        signed = -float(logical_deg) if invert else float(logical_deg)
        return max(-90.0, min(90.0, signed + float(offset_deg)))

    def _angle_to_duty_pct(self, hw_deg: float) -> float:
        """Convert servo angle (-90..+90 deg) to 50 Hz (20 ms period) hardware PWM duty cycle (%)."""
        frac = (max(-90.0, min(90.0, hw_deg)) + 90.0) / 180.0
        pulse_ms = self.min_pulse_ms + frac * (self.max_pulse_ms - self.min_pulse_ms)
        return (pulse_ms / 20.0) * 100.0

    def _apply_pan(self, pan_deg: float) -> None:
        hw = self._hw_angle(pan_deg, self.pan_offset_deg, self.invert_pan)
        if self.backend == "hwpwm" and self._pan_hw is not None:
            duty = self._angle_to_duty_pct(hw)
            if not self._pan_attached:
                self._pan_hw.start(duty)
                self._pan_attached = True
            else:
                self._pan_hw.change_duty_cycle(duty)
        elif self.backend == "gpio" and self._pan_hw is not None:
            self._pan_hw.angle = hw
            self._pan_attached = True
        elif self.backend == "pca9685" and self._pan_hw is not None:
            self._pan_hw.angle = max(0.0, min(180.0, 90.0 + hw))
            self._pan_attached = True

    def _apply_tilt(self, tilt_deg: float) -> None:
        hw = self._hw_angle(tilt_deg, self.tilt_offset_deg, self.invert_tilt)
        if self.backend == "hwpwm" and self._tilt_hw is not None:
            duty = self._angle_to_duty_pct(hw)
            if not self._tilt_attached:
                self._tilt_hw.start(duty)
                self._tilt_attached = True
            else:
                self._tilt_hw.change_duty_cycle(duty)
        elif self.backend == "gpio" and self._tilt_hw is not None:
            self._tilt_hw.angle = hw
            self._tilt_attached = True
        elif self.backend == "pca9685" and self._tilt_hw is not None:
            self._tilt_hw.angle = max(0.0, min(180.0, 90.0 + hw))
            self._tilt_attached = True

    def _detach_pan(self) -> None:
        if self.backend == "hwpwm" and self._pan_hw is not None:
            if self._pan_attached:
                self._pan_hw.stop()
            self._pan_attached = False
        elif self.backend == "gpio" and self._pan_hw is not None:
            if hasattr(self._pan_hw, "detach"):
                self._pan_hw.detach()
            else:
                self._pan_hw.value = None
            self._pan_attached = False

    def _detach_tilt(self) -> None:
        if self.backend == "hwpwm" and self._tilt_hw is not None:
            if self._tilt_attached:
                self._tilt_hw.stop()
            self._tilt_attached = False
        elif self.backend == "gpio" and self._tilt_hw is not None:
            if hasattr(self._tilt_hw, "detach"):
                self._tilt_hw.detach()
            else:
                self._tilt_hw.value = None
            self._tilt_attached = False

    def _detach_hardware(self) -> None:
        self._detach_pan()
        self._detach_tilt()

    def _step_axis_trapezoidal(
        self,
        cur: float,
        target: float,
        vel: float,
        limits: tuple[float, float],
        dt: float,
    ) -> tuple[float, float]:
        """Advance one axis with bounded max speed and max acceleration (trapezoidal profile)."""
        err = target - cur
        dist = abs(err)
        if dist < self.deadband_deg:
            return target, 0.0
        direction = 1.0 if err > 0.0 else -1.0
        max_v = self.slew_deg_per_sec
        max_a = self.max_accel_deg_s2
        # Braking speed limit so we decelerate smoothly without overshoot
        brake_v = (2.0 * max_a * dist) ** 0.5
        desired_v = direction * min(max_v, brake_v)
        dv = desired_v - vel
        max_dv = max_a * dt
        new_vel = vel + max(-max_dv, min(max_dv, dv))
        step = new_vel * dt
        if abs(step) >= dist and (step * err) > 0.0:
            return self._clamp(target, limits), 0.0
        new_pos = self._clamp(cur + step, limits)
        if abs(target - new_pos) < self.deadband_deg:
            return self._clamp(target, limits), 0.0
        return new_pos, new_vel

    def _slew_loop(self) -> None:
        """~33 Hz speed- & accel-limited slew loop: one servo at a time + configurable idle detach.

        Guarded with try/except so a transient GPIO error can never kill the loop and leave
        a servo stuck in one position.
        """
        dt = 0.03
        while not self._stop_event.is_set():
            time.sleep(dt)
            now_m = time.monotonic()
            try:
                with self._lock:
                    # Keep targets strictly inside current limits so an axis can never starve the other
                    self.target_pan_deg = self._clamp(self.target_pan_deg, self.pan_limits)
                    self.target_tilt_deg = self._clamp(self.target_tilt_deg, self.tilt_limits)

                    dp = self.target_pan_deg - self.pan_deg
                    dtilt = self.target_tilt_deg - self.tilt_deg
                    pan_needs_move = abs(dp) >= self.deadband_deg
                    tilt_needs_move = abs(dtilt) >= self.deadband_deg

                    if self._force_center and not pan_needs_move and not tilt_needs_move:
                        # Already logically at target pose — re-pulse BOTH axes so a servo
                        # that booted or drifted off-center physically moves back to home.
                        self._force_center = False
                        if self.one_servo_at_a_time:
                            self._detach_tilt()
                            self._apply_pan(self.pan_deg)
                            self._pan_last_move_ts = now_m
                            time.sleep(0.18)
                            if self.detach_pan_idle:
                                self._detach_pan()
                            self._apply_tilt(self.tilt_deg)
                            self._tilt_last_move_ts = time.monotonic()
                        else:
                            self._apply_pan(self.pan_deg)
                            self._pan_last_move_ts = now_m
                            self._apply_tilt(self.tilt_deg)
                            self._tilt_last_move_ts = now_m

                    if not pan_needs_move:
                        self._pan_vel_deg_s = 0.0
                    if not tilt_needs_move:
                        self._tilt_vel_deg_s = 0.0

                    if pan_needs_move or tilt_needs_move:
                        self._force_center = False
                        if self.one_servo_at_a_time:
                            if pan_needs_move and (not tilt_needs_move or abs(dp) >= abs(dtilt)):
                                if self.detach_tilt_idle:
                                    self._detach_tilt()
                                self._tilt_vel_deg_s = 0.0
                                self.pan_deg, self._pan_vel_deg_s = self._step_axis_trapezoidal(
                                    self.pan_deg, self.target_pan_deg, self._pan_vel_deg_s, self.pan_limits, dt
                                )
                                self._apply_pan(self.pan_deg)
                                self._pan_last_move_ts = now_m
                            elif tilt_needs_move:
                                if self.detach_pan_idle:
                                    self._detach_pan()
                                self._pan_vel_deg_s = 0.0
                                self.tilt_deg, self._tilt_vel_deg_s = self._step_axis_trapezoidal(
                                    self.tilt_deg, self.target_tilt_deg, self._tilt_vel_deg_s, self.tilt_limits, dt
                                )
                                self._apply_tilt(self.tilt_deg)
                                self._tilt_last_move_ts = now_m
                        else:
                            if pan_needs_move:
                                self.pan_deg, self._pan_vel_deg_s = self._step_axis_trapezoidal(
                                    self.pan_deg, self.target_pan_deg, self._pan_vel_deg_s, self.pan_limits, dt
                                )
                                self._apply_pan(self.pan_deg)
                                self._pan_last_move_ts = now_m
                            if tilt_needs_move:
                                self.tilt_deg, self._tilt_vel_deg_s = self._step_axis_trapezoidal(
                                    self.tilt_deg, self.target_tilt_deg, self._tilt_vel_deg_s, self.tilt_limits, dt
                                )
                                self._apply_tilt(self.tilt_deg)
                                self._tilt_last_move_ts = now_m

                    if self.detach_idle_s > 0:
                        if (
                            self.detach_pan_idle
                            and not pan_needs_move
                            and self._pan_attached
                            and (now_m - self._pan_last_move_ts) >= self.detach_idle_s
                        ):
                            self._detach_pan()
                        if (
                            self.detach_tilt_idle
                            and not tilt_needs_move
                            and self._tilt_attached
                            and (now_m - self._tilt_last_move_ts) >= self.detach_idle_s
                        ):
                            self._detach_tilt()
            except Exception as exc:
                print(f"[Servo:{self.backend}] Slew loop recovered from error: {exc}", flush=True)

    def current_angles(self) -> tuple[float, float]:
        with self._lock:
            return (self.pan_deg, self.tilt_deg)

    def handle_command(self, payload: dict) -> dict:
        cmd_type = str(payload.get("type", "move")).lower()
        now = time.time()

        with self._lock:
            if cmd_type == "ping":
                return self._state_unlocked(now)

            if cmd_type == "detach":
                self.target_pan_deg = self.pan_deg
                self.target_tilt_deg = self.tilt_deg
                self._detach_hardware()
                return self._state_unlocked(now)

            if cmd_type == "set_zero":
                # Promote current physical servo position to logical (0, 0) center trim
                self.pan_offset_deg = max(-60.0, min(60.0, self.pan_offset_deg + self.pan_deg))
                self.tilt_offset_deg = max(-60.0, min(60.0, self.tilt_offset_deg + self.tilt_deg))
                self.pan_deg = 0.0
                self.tilt_deg = 0.0
                self.target_pan_deg = 0.0
                self.target_tilt_deg = 0.0
                self.last_zone = "ZERO_CALIBRATED"
                self._detach_hardware()
                print(
                    f"[Servo:{self.backend}] Zero calibrated: pan_offset={self.pan_offset_deg:+.1f}deg "
                    f"tilt_offset={self.tilt_offset_deg:+.1f}deg",
                    flush=True,
                )
                return self._state_unlocked(now)

            if cmd_type == "calibrate":
                if "pan_offset_deg" in payload:
                    self.pan_offset_deg = max(-60.0, min(60.0, float(payload["pan_offset_deg"])))
                if "tilt_offset_deg" in payload:
                    self.tilt_offset_deg = max(-60.0, min(60.0, float(payload["tilt_offset_deg"])))
                if "pan_limits" in payload and len(payload["pan_limits"]) == 2:
                    lo, hi = float(payload["pan_limits"][0]), float(payload["pan_limits"][1])
                    self.pan_limits = (max(-90.0, min(-5.0, lo)), min(90.0, max(5.0, hi)))
                if "tilt_limits" in payload and len(payload["tilt_limits"]) == 2:
                    lo, hi = float(payload["tilt_limits"][0]), float(payload["tilt_limits"][1])
                    self.tilt_limits = (max(-90.0, min(-5.0, lo)), min(90.0, max(5.0, hi)))
                if "slew_deg_per_sec" in payload:
                    self.slew_deg_per_sec = max(25.0, min(260.0, float(payload["slew_deg_per_sec"])))
                if "max_accel_deg_s2" in payload:
                    self.max_accel_deg_s2 = max(40.0, min(1200.0, float(payload["max_accel_deg_s2"])))
                if "home_pan_deg" in payload:
                    self.home_pan_deg = self._clamp(float(payload["home_pan_deg"]), self.pan_limits)
                if "home_tilt_deg" in payload:
                    self.home_tilt_deg = self._clamp(float(payload["home_tilt_deg"]), self.tilt_limits)
                if "detach_pan_idle" in payload:
                    self.detach_pan_idle = bool(payload["detach_pan_idle"])
                if "detach_tilt_idle" in payload:
                    self.detach_tilt_idle = bool(payload["detach_tilt_idle"])
                if "detach_idle_s" in payload:
                    self.detach_idle_s = max(0.0, float(payload["detach_idle_s"]))
                if "one_servo_at_a_time" in payload:
                    self.one_servo_at_a_time = bool(payload["one_servo_at_a_time"])
                if "invert_pan" in payload:
                    self.invert_pan = bool(payload["invert_pan"])
                if "invert_tilt" in payload:
                    self.invert_tilt = bool(payload["invert_tilt"])
                self.target_pan_deg = self._clamp(self.target_pan_deg, self.pan_limits)
                self.target_tilt_deg = self._clamp(self.target_tilt_deg, self.tilt_limits)
                return self._state_unlocked(now)

            zone = payload.get("zone")
            if cmd_type in ("center", "home"):
                new_pan, new_tilt = self.home_pan_deg, self.home_tilt_deg
                self.last_zone = "HOME" if cmd_type == "home" else "CENTER"
                self._force_center = True
            elif cmd_type in ("delta", "boundary_trigger"):
                d_pan = float(payload.get("d_pan_deg", 0.0))
                d_tilt = float(payload.get("d_tilt_deg", 0.0))
                new_pan = self._clamp(self.target_pan_deg + d_pan, self.pan_limits)
                new_tilt = self._clamp(self.target_tilt_deg + d_tilt, self.tilt_limits)
                if zone:
                    self.last_zone = str(zone)
            elif cmd_type == "move":
                raw_pan = payload.get("pan_deg", self.target_pan_deg)
                raw_tilt = payload.get("tilt_deg", self.target_tilt_deg)
                new_pan = self._clamp(float(raw_pan), self.pan_limits)
                new_tilt = self._clamp(float(raw_tilt), self.tilt_limits)
                if zone:
                    self.last_zone = str(zone)
            else:
                state = self._state_unlocked(now)
                state["ok"] = False
                state["error"] = f"Unknown command type: {cmd_type}"
                return state

            changed = (
                abs(new_pan - self.target_pan_deg) >= 0.4
                or abs(new_tilt - self.target_tilt_deg) >= 0.4
                or cmd_type in ("center", "home")
            )
            if not changed:
                return self._state_unlocked(now)

            self.target_pan_deg = new_pan
            self.target_tilt_deg = new_tilt
            self.command_count += 1
            self.last_command_ts = now

            if now - self._last_log_ts >= 0.25 or cmd_type in ("boundary_trigger", "center"):
                self._last_log_ts = now
                z_tag = f" zone={zone}" if zone else ""
                print(
                    f"[Servo:{self.backend}] cmd={cmd_type}{z_tag} "
                    f"target_pan={new_pan:+.1f}deg target_tilt={new_tilt:+.1f}deg (#{self.command_count})",
                    flush=True,
                )

            return self._state_unlocked(now)

    def state(self) -> dict:
        with self._lock:
            return self._state_unlocked(time.time())

    def _state_unlocked(self, now: float) -> dict:
        return {
            "ok": True,
            "backend": self.backend,
            "pwm_driver": self.pwm_driver,
            "pan_pin": self.pan_pin,
            "tilt_pin": self.tilt_pin,
            "pan_deg": round(self.pan_deg, 2),
            "tilt_deg": round(self.tilt_deg, 2),
            "target_pan_deg": round(self.target_pan_deg, 2),
            "target_tilt_deg": round(self.target_tilt_deg, 2),
            "pan_offset_deg": round(self.pan_offset_deg, 2),
            "tilt_offset_deg": round(self.tilt_offset_deg, 2),
            "pan_limits": list(self.pan_limits),
            "tilt_limits": list(self.tilt_limits),
            "home_pan_deg": round(self.home_pan_deg, 2),
            "home_tilt_deg": round(self.home_tilt_deg, 2),
            "slew_deg_per_sec": round(self.slew_deg_per_sec, 1),
            "max_accel_deg_s2": round(self.max_accel_deg_s2, 1),
            "detach_pan_idle": self.detach_pan_idle,
            "detach_tilt_idle": self.detach_tilt_idle,
            "invert_pan": self.invert_pan,
            "invert_tilt": self.invert_tilt,
            "pan_attached": self._pan_attached,
            "tilt_attached": self._tilt_attached,
            "last_zone": self.last_zone,
            "command_count": self.command_count,
            "last_command_ts": self.last_command_ts,
            "t": now,
        }

    def close(self) -> None:
        self._stop_event.set()
        self._slew_thread.join(timeout=1.0)
        with self._lock:
            self._detach_hardware()
            if self.backend == "gpio":
                if self._pan_hw is not None:
                    self._pan_hw.close()
                if self._tilt_hw is not None:
                    self._tilt_hw.close()


class ServoUDPListener(threading.Thread):
    """Non-blocking UDP server receiving real-time servo triggers from the host PC."""

    def __init__(self, port: int, driver: ServoGimbalDriver, meta_fn) -> None:
        super().__init__(daemon=True, name="servo-udp-listener")
        self.port = port
        self.driver = driver
        self.meta_fn = meta_fn
        self._stop_event = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("0.0.0.0", port))
        self._sock.settimeout(0.5)

    def run(self) -> None:
        print(f"[Servo] Listening for UDP triggers on udp://0.0.0.0:{self.port}", flush=True)
        while not self._stop_event.is_set():
            try:
                data, addr = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                payload = json.loads(data.decode("utf-8"))
                resp = self.driver.handle_command(payload)
                resp.update(self.meta_fn())
            except Exception as exc:
                resp = {"ok": False, "error": str(exc), "t": time.time()}

            try:
                self._sock.sendto(json.dumps(resp).encode("utf-8"), addr)
            except OSError:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._sock.close()
        except OSError:
            pass


# Shared runtime references initialized in main()
output: LatestFrameBuffer
servo_driver: ServoGimbalDriver
stream_meta: dict = {}


class StreamHandler(server.BaseHTTPRequestHandler):
    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            content = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif self.path == "/health":
            self._send_json(
                {
                    "ok": True,
                    **stream_meta,
                    "frame_seq": output.frame_seq,
                    "servo": servo_driver.state(),
                }
            )
        elif self.path == "/servo":
            self._send_json(servo_driver.state())
        elif self.path == "/stream.mjpg":
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            # small send buffer: a slow client skips frames instead of queueing them
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 256 * 1024)
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            try:
                while True:
                    with output.condition:
                        output.condition.wait()
                        frame = output.frame
                        frame_ts_ms = output.last_frame_ts * 1000.0
                        pan_deg = output.pan_deg
                        tilt_deg = output.tilt_deg
                    if frame is None:
                        continue
                    self.wfile.write(b"--FRAME\r\n")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame)))
                    self.send_header("X-Timestamp-Ms", f"{frame_ts_ms:.2f}")
                    self.send_header("X-Pan-Deg", f"{pan_deg:.2f}")
                    self.send_header("X-Tilt-Deg", f"{tilt_deg:.2f}")
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/servo":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                resp = servo_driver.handle_command(payload)
                self._send_json(resp, 200 if resp.get("ok") else 400)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
        else:
            self.send_error(404)

    def log_message(self, format: str, *args) -> None:
        return


class ThreadedHTTPServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def setup_focus(cam: Picamera2, focus_val: str | float) -> float | None:
    if focus_val == "continuous":
        cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})
        return None
    if focus_val == "once":
        ok = cam.autofocus_cycle()
        pos = float(cam.capture_metadata()["LensPosition"])
        cam.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": pos})
        print(f"Focus locked at {pos:.2f} dioptres (success={ok})", flush=True)
        return pos
    pos = float(focus_val)
    cam.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": pos})
    print(f"Manual focus set to {pos:.2f} dioptres", flush=True)
    return pos


def lock_colour(cam: Picamera2) -> None:
    time.sleep(2)
    md = cam.capture_metadata()
    exposure, gain = md["ExposureTime"], md["AnalogueGain"]
    if exposure >= 10000:
        new_exposure = min(round(exposure / 10000), 3) * 10000
        gain = max(1.0, gain * exposure / new_exposure)
        exposure = new_exposure
    cam.set_controls(
        {
            "AeEnable": False,
            "ExposureTime": exposure,
            "AnalogueGain": gain,
            "AwbEnable": False,
            "ColourGains": md["ColourGains"],
        }
    )
    print(f"Locked: exposure={exposure}us gain={gain:.2f} colour={md['ColourGains']}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Taurus Pi 4B Camera + GPIO 12/13 Servo Edge Node")
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--bitrate", type=int, default=BITRATE)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--servo-port", type=int, default=SERVO_PORT)
    parser.add_argument("--focus", default=str(FOCUS), help='"once", "continuous", or dioptres float')
    parser.add_argument("--lock-colour", action="store_true", default=LOCK_COLOUR)
    parser.add_argument("--servo-backend", choices=["hwpwm", "gpio", "mock", "pca9685"], default="hwpwm")
    parser.add_argument("--pan-pin", type=int, default=DEFAULT_PAN_PIN)
    parser.add_argument("--tilt-pin", type=int, default=DEFAULT_TILT_PIN)
    parser.add_argument("--pan-ch", type=int, default=0)
    parser.add_argument("--tilt-ch", type=int, default=1)
    parser.add_argument("--pan-min", type=float, default=-90.0)
    parser.add_argument("--pan-max", type=float, default=90.0)
    parser.add_argument("--tilt-min", type=float, default=-90.0)
    parser.add_argument("--tilt-max", type=float, default=90.0)
    parser.add_argument("--invert-pan", action="store_true", default=False)
    parser.add_argument("--invert-tilt", action="store_true", default=False)
    parser.add_argument("--slew-rate", type=float, default=90.0, help="Max servo speed (deg/s)")
    parser.add_argument("--max-accel", type=float, default=240.0, help="Max servo acceleration (deg/s^2)")
    parser.add_argument("--detach-idle", type=float, default=0.25, help="Seconds after settle before PWM detach")
    parser.add_argument("--home-pan", type=float, default=0.0, help="Home pan angle (deg)")
    parser.add_argument("--home-tilt", type=float, default=0.0, help="Home tilt angle (deg)")
    parser.add_argument(
        "--detach-pan-idle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Detach pan servo PWM when idle (default: True)",
    )
    parser.add_argument(
        "--detach-tilt-idle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Detach tilt servo PWM when idle (default: True — prevents software PWM jitter)",
    )
    parser.add_argument(
        "--no-rotate-180",
        dest="rotate_180",
        action="store_false",
        default=True,
        help="Disable default 180-degree hardware flip (camera is upside down on servo bracket by default)",
    )
    return parser.parse_args()


def main() -> None:
    global output, servo_driver, stream_meta
    args = parse_args()
    focus_setting: str | float = (
        args.focus if args.focus in ("once", "continuous") else float(args.focus)
    )

    servo_driver = ServoGimbalDriver(
        backend=args.servo_backend,
        pan_pin=args.pan_pin,
        tilt_pin=args.tilt_pin,
        pan_channel=args.pan_ch,
        tilt_channel=args.tilt_ch,
        pan_limits=(args.pan_min, args.pan_max),
        tilt_limits=(args.tilt_min, args.tilt_max),
        slew_deg_per_sec=args.slew_rate,
        max_accel_deg_s2=args.max_accel,
        detach_idle_s=args.detach_idle,
        detach_pan_idle=args.detach_pan_idle,
        detach_tilt_idle=args.detach_tilt_idle,
        home_pan_deg=args.home_pan,
        home_tilt_deg=args.home_tilt,
        invert_pan=args.invert_pan,
        invert_tilt=args.invert_tilt,
    )

    picam2 = Picamera2()
    cam_transform = Transform(hflip=1, vflip=1) if args.rotate_180 else Transform()
    config = picam2.create_video_configuration(
        main={"size": (args.width, args.height), "format": "YUV420"},
        sensor={"output_size": (2304, 1296), "bit_depth": 10},
        colour_space=ColorSpace.Sycc(),
        transform=cam_transform,
        controls={
            "FrameRate": args.fps,
            "AeExposureMode": controls.AeExposureModeEnum.Short,
            "NoiseReductionMode": controls.draft.NoiseReductionModeEnum.Fast,
        },
        buffer_count=4,
    )
    picam2.configure(config)
    output = LatestFrameBuffer(angle_fn=servo_driver.current_angles)
    picam2.start_recording(MJPEGEncoder(bitrate=args.bitrate), FileOutput(output))

    lens_pos = setup_focus(picam2, focus_setting)
    if args.lock_colour:
        lock_colour(picam2)

    stream_meta = {
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "bitrate": args.bitrate,
        "rotate_180": bool(args.rotate_180),
        "focus": lens_pos if lens_pos is not None else focus_setting,
        "servo_port": args.servo_port,
        "pan_pin": args.pan_pin,
        "tilt_pin": args.tilt_pin,
    }

    udp_listener = ServoUDPListener(args.servo_port, servo_driver, lambda: stream_meta)
    udp_listener.start()

    ip = get_local_ip()
    try:
        httpd = ThreadedHTTPServer(("0.0.0.0", args.port), StreamHandler)
        print(
            f"Streaming MJPEG on http://{ip}:{args.port}/stream.mjpg "
            f"({args.width}x{args.height} @ {args.fps}fps, {args.bitrate // 1_000_000}Mbps)",
            flush=True,
        )
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        udp_listener.stop()
        picam2.stop_recording()
        servo_driver.close()


if __name__ == "__main__":
    main()
