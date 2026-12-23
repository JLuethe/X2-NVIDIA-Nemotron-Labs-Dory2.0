"""Inspect the CDSP or explicitly cycle this remote processor on a stuck host."""
import argparse
import os
from pathlib import Path
import signal
import stat
import time


def locate(root=Path("/sys/class/remoteproc")):
    matches = [p for p in root.glob("remoteproc*") if (p/"name").read_text().strip()=="cdsp"]
    if len(matches)!=1:
        raise RuntimeError("Expected exactly one CDSP")
    return matches[0]


def owners():
    devices = {os.stat("/dev/fastrpc-cdsp").st_rdev}
    secure = Path("/dev/fastrpc-cdsp-secure")
    if secure.exists():
        devices.add(secure.stat().st_rdev)
    users = set()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            for fd in (proc/"fd").iterdir():
                try:
                    desc = fd.stat()
                except FileNotFoundError:
                    continue
                if stat.S_ISCHR(desc.st_mode) and desc.st_rdev in devices:
                    users.add(int(proc.name))
        except ProcessLookupError:
            continue
        except FileNotFoundError:
            if proc.exists():
                raise
    return users


def wait_ready(state):
    for _ in range(100):
        if state.read_text().strip()=="running" and Path("/dev/fastrpc-cdsp").exists():
            return
        time.sleep(.1)
    raise RuntimeError("CDSP or FastRPC device did not return")


def restart(state, in_use=owners, ready=wait_ready):
    if state.read_text().strip()!="running":
        raise RuntimeError("Expected a running CDSP")
    users = in_use()
    if users:
        raise RuntimeError(f"Close CDSP clients first. PIDs {sorted(users)}")
    # Defer terminal interruption until the paired start has been issued.
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM, signal.SIGHUP})
    try:
        state.write_text("stop")
        state.write_text("start")
        ready(state)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart",action="store_true",
                        help="Interrupt all CDSP services. Only for persistent session failures.")
    args = parser.parse_args()
    proc = locate()
    state = proc/"state"
    print(proc, "cdsp", state.read_text().strip(),flush=True)
    if args.restart:
        if os.geteuid()!=0:
            parser.error("CDSP restart requires administrator access")
        restart(state)
        print("CDSP running. Check device permissions and test an actual model load.")


if __name__=="__main__":
    main()
