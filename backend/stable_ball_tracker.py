"""Zero-lag standalone runner for the minimal deadband pan-tilt yellow ball tracker.

Rules:
  1. NO BALL = NO MOVEMENT (zero servo pulses).
  2. Ball enters view -> confirm over 5 consecutive frames.
  3. Inside central 30% width x 50% height deadband -> NO MOVEMENT.
  4. Outside deadband for 3 frames -> smooth proportional single-servo steps until inside inner 80%.
  5. Ball gone -> stop immediately and stay at current position.

Keys:
  t = toggle tracking ON/OFF (use OFF for the 2-minute stream stillness test)
  r = reset confirmation state (stay at current position)
  f = toggle 180-degree frame flip
  m = toggle yellow HSV mask overlay
  x = toggle invert pan
  y = toggle invert tilt
  q = quit

Usage:
  .venv\\Scripts\\python.exe backend\\stable_ball_tracker.py
  .venv\\Scripts\\python.exe backend\\stable_ball_tracker.py --no-track   # 2-min stillness test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from digital_twin.pipeline import CustomPiStreamReader
from taurus.config import YellowDetectorConfig
from taurus.tracking.boundary_tracker import AsyncPiServoSender
from taurus.tracking.stable_tracker import (
    DEFAULT_CONFIG_PATH,
    StableBallTracker,
    draw_tracker_overlay,
    load_stable_tracker_config,
)
from taurus.vision.yellow_detector import YellowBallDetector, build_yellow_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal Deadband Pan-Tilt Yellow Ball Tracker")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to tracker_config.json")
    parser.add_argument("--pi-host", default=None, help="Override Pi hostname/IP")
    parser.add_argument("--pi-stream-port", type=int, default=None)
    parser.add_argument("--pi-servo-port", type=int, default=None)
    parser.add_argument("--flip-180", action="store_true", help="Rotate incoming frames 180 degrees in software")
    parser.add_argument("--no-track", action="store_true", help="Stream only with tracking OFF (2-min stillness test)")
    parser.add_argument("--dry-run", action="store_true", help="Run detection & overlay without sending servo commands")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_stable_tracker_config(args.config)
    if args.pi_host:
        cfg.pi_host = args.pi_host
    if args.pi_stream_port is not None:
        cfg.pi_stream_port = args.pi_stream_port
    if args.pi_servo_port is not None:
        cfg.pi_servo_port = args.pi_servo_port

    det_cfg = YellowDetectorConfig(
        hsv_lower=cfg.hsv_lower,
        hsv_upper=cfg.hsv_upper,
        min_area_px=cfg.min_area_px,
        min_radius_px=cfg.min_radius_px,
        max_radius_px=cfg.max_radius_px,
        min_circularity=cfg.min_circularity,
        min_solidity=cfg.min_solidity,
        min_extent=cfg.min_extent,
        max_extent=cfg.max_extent,
        min_fill_ratio=cfg.min_fill_ratio,
        min_aspect_ratio=cfg.min_aspect_ratio,
    )
    detector = YellowBallDetector(det_cfg)

    sender = None if args.dry_run else AsyncPiServoSender(cfg.pi_host, cfg.pi_servo_port, enabled=True)
    if sender is not None:
        ack = sender.send_sync(cfg.servo_calibrate_payload())
        if ack and ack.get("ok"):
            print(
                f"[DeadbandTracker] Synced Pi servo config ({ack.get('pwm_driver')}): "
                f"detach_pan={cfg.detach_pan_when_idle} detach_tilt={cfg.detach_tilt_when_idle}",
                flush=True,
            )
        else:
            print(f"[DeadbandTracker] Warning: no initial UDP ack from {cfg.pi_host}:{cfg.pi_servo_port}", flush=True)

    tracker = StableBallTracker(config=cfg, sender=sender)
    reader = CustomPiStreamReader(cfg.pi_host, cfg.pi_stream_port)
    reader.start()

    tracking_on = not args.no_track
    flip_180 = bool(args.flip_180)
    show_mask = False
    last_seq = 0
    window = "Taurus Deadband Ball Tracker"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    print(
        f"[DeadbandTracker] Stream http://{cfg.pi_host}:{cfg.pi_stream_port}/stream.mjpg "
        f"(tracking={'ON' if tracking_on else 'OFF'} | keys: t=track on/off, r=reset, f=flip180, m=mask, x/y=invert, q=quit)",
        flush=True,
    )

    try:
        while True:
            pkt = reader.wait_next(last_seq, timeout=0.25)
            now = time.monotonic()

            if pkt is None:
                placeholder = np.full((720, 1280, 3), (14, 18, 24), dtype=np.uint8)
                cv2.putText(
                    placeholder,
                    f"Waiting for Pi stream at {cfg.pi_host}:{cfg.pi_stream_port}/stream.mjpg ...",
                    (80, 360),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (190, 205, 225),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(window, placeholder)
            else:
                last_seq = pkt.seq
                arr = np.frombuffer(pkt.jpeg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                if flip_180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)

                fh, fw = frame.shape[:2]
                dets = detector.detect(frame, timestamp_seconds=now)

                if tracking_on:
                    cmd = tracker.update(
                        balls=dets,
                        frame_w=fw,
                        frame_h=fh,
                        now=now,
                        pan_deg=pkt.pan_deg,
                        tilt_deg=pkt.tilt_deg,
                    )
                    if cmd is not None:
                        print(
                            f"[{time.strftime('%H:%M:%S')}] MOVE {cmd.axis.upper()} "
                            f"d_pan={cmd.d_pan_deg:+.1f} d_tilt={cmd.d_tilt_deg:+.1f} | {cmd.reason}",
                            flush=True,
                        )
                else:
                    tracker.reset()
                    tracker.last_reason = "TRACKING OFF — stream stillness test (zero servo commands)"

                snap = tracker.snapshot()
                vis = draw_tracker_overlay(frame, snap)
                if show_mask:
                    mask = build_yellow_mask(frame, cfg.hsv_lower, cfg.hsv_upper)
                    mask_bgr = np.zeros_like(vis)
                    mask_bgr[mask > 0] = (0, 235, 255)
                    vis = cv2.addWeighted(vis, 0.55, mask_bgr, 0.65, 0)

                for det in dets:
                    x1, y1 = max(0, det.bbox_x), max(0, det.bbox_y)
                    x2, y2 = min(fw - 1, det.bbox_x + det.bbox_w), min(fh - 1, det.bbox_y + det.bbox_h)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 235, 255), 3, cv2.LINE_AA)
                    cv2.circle(
                        vis,
                        (int(round(det.center_x)), int(round(det.center_y))),
                        4,
                        (60, 255, 110),
                        -1,
                        cv2.LINE_AA,
                    )

                cv2.imshow(window, vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("t"):
                tracking_on = not tracking_on
                if not tracking_on:
                    tracker.reset()
                print(f"[DeadbandTracker] tracking={'ON' if tracking_on else 'OFF'}", flush=True)
            elif key == ord("r"):
                tracker.reset()
                print("[DeadbandTracker] Reset confirmation state (staying at current pose).", flush=True)
            elif key == ord("f"):
                flip_180 = not flip_180
                print(f"[DeadbandTracker] flip_180={flip_180}", flush=True)
            elif key == ord("m"):
                show_mask = not show_mask
            elif key == ord("x"):
                cfg.invert_pan = not cfg.invert_pan
                print(f"[DeadbandTracker] invert_pan={cfg.invert_pan}", flush=True)
            elif key == ord("y"):
                cfg.invert_tilt = not cfg.invert_tilt
                print(f"[DeadbandTracker] invert_tilt={cfg.invert_tilt}", flush=True)
    finally:
        reader.stop()
        if sender is not None:
            sender.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
