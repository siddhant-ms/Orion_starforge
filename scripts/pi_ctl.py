"""Control helper for the Taurus Raspberry Pi edge node (pihost.local).

Subcommands:
  start       Deploy latest cam_stream.py and start on Pi with GPIO 12/13 servos
  start-mock  Deploy latest cam_stream.py and start on Pi with mock servo backend
  stop        Stop cam_stream.py on the Raspberry Pi
  status      Query http://pihost.local:7123/health and print live status
  center      Send UDP center (0, 0) command to Pi servos
  test-servos Send a gentle TOP_RIGHT (+10 pan, +8 tilt) test trigger, then center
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
REMOTE_CAM_SCRIPT = "/home/sidd8080/Taurus_starforge/cam_stream.py"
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


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    action = sys.argv[1].lower()
    if action == "start":
        return cmd_start("gpio")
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
    print(f"Unknown action: {action}\n{__doc__}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
