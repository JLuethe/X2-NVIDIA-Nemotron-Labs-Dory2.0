"""Serialize short local workloads and stop our process group before the system cutoff."""

import fcntl
import os
from pathlib import Path
from contextlib import suppress
import signal
import subprocess
import sys
import time


def peak():
    # PMIC and peripheral hwmon reads can block for seconds on this X2.
    readings = []
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (
                zone.joinpath("type")
                .read_text()
                .startswith(("cpu", "nsp", "gpu", "ddr", "qmx"))
            ):
                readings.append(int(zone.joinpath("temp").read_text()))
        except (OSError, ValueError):
            continue
    if not readings:
        raise RuntimeError("No temperature readings")
    return max(readings) / 1000


def run(command):
    deadline = time.monotonic() + 30
    while (maximum := peak()) >= 65:
        if time.monotonic() > deadline:
            raise RuntimeError("Too warm to start")
        time.sleep(1)
    # Keep timeout and its descendants in the monitored process group.
    if Path(command[0]).name == "timeout" and "--foreground" not in command:
        command = [command[0], "--foreground", *command[1:]]
    p = subprocess.Popen(
        command, start_new_session=True, env=dict(os.environ, DORY_GUARDED="1")
    )
    try:
        while p.poll() is None:
            maximum = max(maximum, peak())
            if maximum >= 78:
                raise RuntimeError("Thermal stop")
            time.sleep(0.25)
        return p.returncode
    finally:
        # A server may outlive its parent after a timeout.
        with suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGTERM)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                p.poll()
                os.killpg(p.pid, 0)
                time.sleep(0.05)
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        print(f"Peak sampled temperature {maximum:.1f} C", file=sys.stderr)


if __name__ == "__main__":
    if not sys.argv[1:]:
        raise SystemExit("Usage: cool-run.py command [args ...]")
    lock = Path(__file__).resolve().parents[1] / ".local/thermal.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        raise SystemExit(run(sys.argv[1:]))
