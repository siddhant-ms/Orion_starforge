"""Manual interactive test script for the Raspberry Pi tilt servo on GPIO 13.

Run directly on the Raspberry Pi (after stopping cam_stream.py so GPIO13 is free):
  pkill -x python3 || true
  python3 test_tilt_gpio13.py

Type any angle from -60 to 60 (degrees), '0' for level center, 'none' to detach PWM,
or 'q' to quit cleanly.

Calibration guide:
  1. Type '0' -> servo moves to its electrical center (1.5 ms pulse).
  2. Type '30' and '-30':
       - If +30 looks UP and -30 looks DOWN  -> set "invert_tilt": false in tracker_config.json.
       - If -30 looks UP and +30 looks DOWN  -> set "invert_tilt": true  in tracker_config.json.
  3. If NEITHER +45 nor -45 looks above level:
       - Type '0' (servo holds midpoint), unscrew the tilt servo horn,
         refit the arm with the camera pointing LEVEL forward, tighten the screw,
         then retest +45 (up) and -30 (down).
  4. Target safe range: ~45 deg UP and ~30 deg DOWN (stop earlier if it binds or buzzes).
"""

from __future__ import annotations

import argparse
import sys
import time

MIN_TEST_DEG = -60.0
MAX_TEST_DEG = 60.0


def _make_servo(pin: int, min_pulse_ms: float, max_pulse_ms: float):
    from gpiozero import AngularServo

    factory = None
    driver = "default"
    try:
        from gpiozero.pins.pigpio import PiGPIOFactory

        factory = PiGPIOFactory()
        driver = "pigpio-dma"
    except Exception:
        try:
            from gpiozero.pins.lgpio import LGPIOFactory

            factory = LGPIOFactory()
            driver = "lgpio"
        except Exception:
            factory = None

    servo = AngularServo(
        pin,
        initial_angle=None,
        min_angle=-90.0,
        max_angle=90.0,
        min_pulse_width=min_pulse_ms / 1000.0,
        max_pulse_width=max_pulse_ms / 1000.0,
        pin_factory=factory,
    )
    return servo, driver


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manual GPIO13 Tilt Servo Test (-60 to +60 deg)")
    parser.add_argument("--pin", type=int, default=13, help="BCM GPIO pin (default: 13 / physical pin 33)")
    parser.add_argument("--min-pulse-ms", type=float, default=0.5, help="Min PWM pulse width in ms")
    parser.add_argument("--max-pulse-ms", type=float, default=2.5, help="Max PWM pulse width in ms")
    parser.add_argument("--detach-after", type=float, default=0.0, help="Optional seconds before setting angle=None (0=hold)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        servo, driver = _make_servo(args.pin, args.min_pulse_ms, args.max_pulse_ms)
    except Exception as exc:
        print(f"[ERROR] Could not open GPIO{args.pin} servo ({exc}). Run this on the Raspberry Pi.", file=sys.stderr)
        return 1

    print("=" * 68)
    print(f" Manual Tilt Servo Test | BCM GPIO{args.pin} (driver={driver})")
    print(f" Allowed angles: {MIN_TEST_DEG:.0f} to {MAX_TEST_DEG:.0f} deg | Commands: <angle>, 0, none, q")
    print("=" * 68)
    print("Tip: Type '0' to center, then test '+30' and '-30' to verify direction.")
    print("     If neither looks above level, type '0', unscrew the servo arm,")
    print("     refit it with the camera LEVEL, and retest +45 (up) and -30 (down).\n")

    try:
        while True:
            try:
                raw = input("tilt angle (-60..60 | 0 | none | q) > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not raw:
                continue
            if raw in ("q", "quit", "exit"):
                break
            if raw in ("none", "detach", "off"):
                servo.angle = None
                print("  -> PWM detached (angle = None)")
                continue

            try:
                angle = float(raw)
            except ValueError:
                print("  [!] Enter a number between -60 and 60, 'none', or 'q'.")
                continue

            if angle < MIN_TEST_DEG or angle > MAX_TEST_DEG:
                clamped = max(MIN_TEST_DEG, min(MAX_TEST_DEG, angle))
                print(f"  [!] Clamped {angle:+.1f} deg -> {clamped:+.1f} deg (safe range {MIN_TEST_DEG:.0f}..{MAX_TEST_DEG:.0f})")
                angle = clamped

            servo.angle = angle
            print(f"  -> GPIO{args.pin} set to {angle:+.1f} deg")
            if args.detach_after > 0:
                time.sleep(args.detach_after)
                servo.angle = None
                print("  -> PWM detached (angle = None)")
    finally:
        servo.angle = None
        servo.close()
        print("Servo detached and closed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
