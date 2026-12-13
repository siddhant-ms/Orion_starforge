"""Control helper for the Taurus Raspberry Pi edge node (pihost.local).

Subcommands:
  start       Deploy latest cam_stream.py and start on Pi with GPIO 12/13 servos
  start-mock  Deploy latest cam_stream.py and start on Pi with mock servo backend
  stop        Stop cam_stream.py on the Raspberry Pi
  status      Query http://pihost.local:7123/health and print live status
  center      Send UDP center (0, 0) command to Pi servos
  test-servos Send a gentle TOP_RIGHT (+10 pan, +8 tilt) test trigger, then center
  check-hw    Check Pi throttling (vcgencmd get_throttled), PWM overlay & rpi-hardware-pwm
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

import httpx
import paramiko

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_CAM_SCRIPT = PROJECT_ROOT / "cam_stream.py"
LOCAL_TILT_TEST_SCRIPT = PROJECT_ROOT / "scripts" / "test_tilt_gpio13.py"
REMOTE_CAM_SCRIPT = "/home/sidd8080/Taurus_starforge/cam_stream.py"
REMOTE_TILT_TEST_SCRIPT = "/home/sidd8080/Taurus_starforge/test_tilt_gpio13.py"
REMOTE_LOG = "/home/sidd8080/Taurus_starforge/cam_stream.log"

PI_HOST = os.getenv("TAURUS_PI_HOST", "pihost.local")
PI_USER = os.getenv("TAURUS_PI_USER", "sidd8080")
PI_PASS = os.getenv("TAURUS_PI_PASS", "pipass")
PI_HTTP_PORT = int(os.getenv("TAURUS_PI_STREAM_PORT", "7123"))
PI_SERVO_PORT = int(os.getenv("TAURUS_PI_SERVO_PORT", "7124"))


def _ssh_connect() -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(PI_HOST, username=PI_USER, password=PI_PASS, timeout=10)
    return client


def _ssh_exec(client: paramiko.SSHClient, cmd: str) -> tuple[int, str, str]:
    _, stdout, stderr = client.exec_command(cmd)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err


def cmd_start(backend: str = "gpio") -> int:
    print(f"[pi_ctl] Connecting to {PI_USER}@{PI_HOST}...")
    client = _ssh_connect()
    try:
        sftp = client.open_sftp()
        sftp.put(str(LOCAL_CAM_SCRIPT), REMOTE_CAM_SCRIPT)
        sftp.close()
        print(f"[pi_ctl] Synced cam_stream.py -> {PI_HOST}:{REMOTE_CAM_SCRIPT}")

        remote_cmd = (
            f"sudo -n iw wlan0 set power_save off 2>/dev/null || true; "
            f"pkill -x python3 2>/dev/null || true; sleep 1; "
            f"nohup python3 -u {REMOTE_CAM_SCRIPT} --servo-backend {backend} "
            f">{REMOTE_LOG} 2>&1 </dev/null & sleep 3; tail -n 12 {REMOTE_LOG}"
        )
        rc, out, err = _ssh_exec(client, remote_cmd)
        if out:
            print(out.strip())
        if err:
            print(err.strip(), file=sys.stderr)
        return rc
    finally:
        client.close()


def cmd_stop() -> int:
    print(f"[pi_ctl] Stopping cam_stream.py on {PI_HOST}...")
    client = _ssh_connect()
    try:
        rc, out, err = _ssh_exec(client, "pkill -x python3 2>/dev/null || true; echo 'Pi node stopped'")
        if out:
            print(out.strip())
        if err:
            print(err.strip(), file=sys.stderr)
        return rc
    finally:
        client.close()


def cmd_status() -> int:
    url = f"http://{PI_HOST}:{PI_HTTP_PORT}/health"
    try:
        resp = httpx.get(url, timeout=3.0)
        resp.raise_for_status()
        data = resp.json()
        print(json.dumps(data, indent=2))
        return 0
    except Exception as exc:
        print(f"[pi_ctl] Pi edge node offline ({url}): {exc}", file=sys.stderr)
        return 1


def _udp_send(payload: dict) -> dict | None:
    ip = socket.gethostbyname(PI_HOST)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(2.0)
    try:
        sock.sendto(json.dumps(payload).encode("utf-8"), (ip, PI_SERVO_PORT))
        data, _ = sock.recvfrom(4096)
        return json.loads(data.decode("utf-8"))
    finally:
        sock.close()


def cmd_center() -> int:
    ack = _udp_send({"type": "center", "t": time.time()})
    print("[pi_ctl] Center ack:", json.dumps(ack))
    return 0 if (ack and ack.get("ok")) else 1


def cmd_test_servos() -> int:
    print("[pi_ctl] Sending TOP_RIGHT boundary test trigger (+10 deg pan, +8 deg tilt)...")
    ack1 = _udp_send(
        {
            "type": "boundary_trigger",
            "zone": "TOP_RIGHT",
            "d_pan_deg": 10.0,
            "d_tilt_deg": 8.0,
            "target_id": "TEST_BALL",
            "t": time.time(),
        }
    )
    print("[pi_ctl] Move ack:", json.dumps(ack1))
    time.sleep(0.7)
    print("[pi_ctl] Returning servos to center (0, 0)...")
    ack2 = _udp_send({"type": "center", "t": time.time()})
    print("[pi_ctl] Center ack:", json.dumps(ack2))
    return 0 if (ack1 and ack1.get("ok") and ack2 and ack2.get("ok")) else 1


def cmd_sync_tilt_test() -> int:
    print(f"[pi_ctl] Connecting to {PI_USER}@{PI_HOST} to upload test_tilt_gpio13.py...")
    client = _ssh_connect()
    try:
        sftp = client.open_sftp()
        sftp.put(str(LOCAL_TILT_TEST_SCRIPT), REMOTE_TILT_TEST_SCRIPT)
        sftp.close()
        print(f"[pi_ctl] Uploaded {REMOTE_TILT_TEST_SCRIPT}")
        print(f"Run via SSH:\n  ssh {PI_USER}@{PI_HOST}\n  pkill -x python3 || true\n  python3 {REMOTE_TILT_TEST_SCRIPT}")
        return 0
    finally:
        client.close()


def _decode_throttled(hex_str: str) -> list[str]:
    flags = {
        0: "Under-voltage detected NOW",
        1: "Arm frequency capped NOW",
        2: "Currently throttled NOW",
        3: "Soft temperature limit active NOW",
        16: "Under-voltage has occurred since boot",
        17: "Arm frequency capping has occurred since boot",
        18: "Throttling has occurred since boot",
        19: "Soft temperature limit has occurred since boot",
    }
    try:
        val = int(hex_str.split("=")[-1].strip(), 16)
    except Exception:
        return [f"Could not parse: {hex_str!r}"]
    if val == 0:
        return ["OK (0x0 — no under-voltage or throttling detected)"]
    return [desc for bit, desc in flags.items() if val & (1 << bit)]


def cmd_check_hw() -> int:
    print(f"[pi_ctl] Running read-only hardware diagnostics on {PI_USER}@{PI_HOST}...")
    client = _ssh_connect()
    try:
        checks = [
            ("vcgencmd get_throttled", "vcgencmd get_throttled"),
            ("boot config pwm lines", "grep -n 'pwm' /boot/firmware/config.txt 2>/dev/null || echo 'NONE'"),
            ("GPIO 12/13 pinmux", "pinctrl get 12,13 2>/dev/null || raspi-gpio get 12,13 2>/dev/null || echo 'N/A'"),
            ("/sys/class/pwm", "ls -la /sys/class/pwm /sys/class/pwm/pwmchip0 2>/dev/null || echo 'NO_PWM_SYSFS'"),
            ("rpi-hardware-pwm", "python3 -c 'import rpi_hardware_pwm; print(rpi_hardware_pwm.__file__)' 2>&1"),
            ("current cam_stream.py", "ps aux | grep -E 'cam_stream|pi_stream' | grep -v grep || echo 'NOT_RUNNING'"),
        ]
        for label, cmd in checks:
            rc, out, err = _ssh_exec(client, cmd)
            print(f"\n=== {label} (rc={rc}) ===")
            if out.strip():
                print(out.strip())
                if label == "vcgencmd get_throttled":
                    for note in _decode_throttled(out.strip()):
                        print(f"  -> {note}")
            if err.strip():
                print("STDERR:", err.strip())
        return 0
    finally:
        client.close()


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    action = sys.argv[1].lower()
    if action == "start":
        return cmd_start("hwpwm")
    if action == "start-mock":
        return cmd_start("mock")
    if action == "stop":
        return cmd_stop()
    if action == "status":
        return cmd_status()
    if action == "center":
        return cmd_center()
    if action == "test-servos":
        return cmd_test_servos()
    if action == "sync-tilt-test":
        return cmd_sync_tilt_test()
    if action == "check-hw":
        return cmd_check_hw()
    print(f"Unknown action: {action}\n{__doc__}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
